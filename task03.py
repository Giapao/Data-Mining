from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml.regression import LinearRegression
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.mllib.linalg.distributed import RowMatrix
from pyspark.mllib.linalg import Vectors as MLLibVectors
from pyspark.sql.types import IntegerType, DoubleType, ArrayType
import numpy as np
import matplotlib.pyplot as plt


class CURDecomposition:
    def __init__(self, r):
        self.r = r
        self.selected_cols = None
        self.selected_rows = None
        self.col_scale = None
        self.row_scale = None
        self.U_pinv_bc = None
        self.C_df = None

    def fit(self, spark, ratings_df, n_users, n_items):
        sc = spark.sparkContext
        r_actual = min(self.r, n_users - 1, n_items - 1)
        
        # Column probabilities (distributed)
        col_norms = ratings_df.groupBy("item_idx").agg(
            F.sum(F.col("rating") ** 2).alias("norm_sq")
        )
        total_col_norm = col_norms.agg(F.sum("norm_sq")).first()[0]
        col_probs_df = col_norms.withColumn(
            "prob", F.col("norm_sq") / total_col_norm
        ).select("item_idx", "prob")
        
        col_probs_list = col_probs_df.orderBy("item_idx").collect()
        col_probs = {row.item_idx: row.prob for row in col_probs_list}
        
        # Row probabilities (distributed)
        row_norms = ratings_df.groupBy("user_idx").agg(
            F.sum(F.col("rating") ** 2).alias("norm_sq")
        )
        total_row_norm = row_norms.agg(F.sum("norm_sq")).first()[0]
        row_probs_df = row_norms.withColumn(
            "prob", F.col("norm_sq") / total_row_norm
        ).select("user_idx", "prob")
        
        row_probs_list = row_probs_df.orderBy("user_idx").collect()
        row_probs = {row.user_idx: row.prob for row in row_probs_list}
        
        # Fill missing probabilities
        all_col_probs = np.array([col_probs.get(j, 1e-10 / n_items) for j in range(n_items)])
        all_col_probs = all_col_probs / all_col_probs.sum()
        
        all_row_probs = np.array([row_probs.get(i, 1e-10 / n_users) for i in range(n_users)])
        all_row_probs = all_row_probs / all_row_probs.sum()
        
        # Select columns and rows
        self.selected_cols = np.random.choice(
            n_items, size=r_actual, replace=False, p=all_col_probs
        ).tolist()
        self.selected_rows = np.random.choice(
            n_users, size=r_actual, replace=False, p=all_row_probs
        ).tolist()
        
        # Scale factors
        self.col_scale = {j: 1.0 / np.sqrt(r_actual * all_col_probs[j]) for j in self.selected_cols}
        self.row_scale = {i: 1.0 / np.sqrt(r_actual * all_row_probs[i]) for i in self.selected_rows}
        
        # Broadcast
        selected_cols_bc = sc.broadcast(set(self.selected_cols))
        col_to_idx_bc = sc.broadcast({j: idx for idx, j in enumerate(self.selected_cols)})
        col_scale_bc = sc.broadcast(self.col_scale)
        
        # Build C matrix as DataFrame (distributed)
        C_entries = ratings_df.filter(F.col("item_idx").isin(self.selected_cols)) \
            .select("user_idx", "item_idx", "rating")
        
        r_size = r_actual
        col_to_idx_local = {j: idx for idx, j in enumerate(self.selected_cols)}
        col_scale_local = self.col_scale
        
        def build_c_vector(ratings_list):
            vec = [0.0] * r_size
            for item_idx, rating in ratings_list:
                if item_idx in col_to_idx_local:
                    idx = col_to_idx_local[item_idx]
                    vec[idx] = rating * col_scale_local[item_idx]
            return Vectors.dense(vec)
        
        build_c_udf = F.udf(build_c_vector, VectorUDT())
        
        self.C_df = C_entries.groupBy("user_idx").agg(
            F.collect_list(F.struct("item_idx", "rating")).alias("ratings")
        ).withColumn(
            "c_vector",
            build_c_udf(F.col("ratings"))
        ).select("user_idx", "c_vector").cache()
        
        # Build W matrix (small: r × r) và SVD
        W_entries = ratings_df.filter(
            F.col("user_idx").isin(self.selected_rows) &
            F.col("item_idx").isin(self.selected_cols)
        )
        
        row_to_idx = {i: idx for idx, i in enumerate(self.selected_rows)}
        row_scale_local = self.row_scale
        
        def build_w_row(user_idx, ratings_list):
            vec = [0.0] * r_size
            for item_idx, rating in ratings_list:
                if item_idx in col_to_idx_local:
                    col_idx = col_to_idx_local[item_idx]
                    scaled = rating * col_scale_local[item_idx] * row_scale_local[user_idx]
                    vec[col_idx] = scaled
            return (row_to_idx[user_idx], vec)
        
        W_rows = W_entries.groupBy("user_idx").agg(
            F.collect_list(F.struct("item_idx", "rating")).alias("ratings")
        ).rdd.map(
            lambda row: build_w_row(row.user_idx, row.ratings)
        ).sortByKey().map(lambda x: MLLibVectors.dense(x[1]))
        
        W_matrix = RowMatrix(W_rows)
        svd = W_matrix.computeSVD(r_actual, computeU=True)
        
        U_local = np.array([row.toArray() for row in svd.U.rows.collect()])
        s = svd.s.toArray()
        V = svd.V.toArray()
        
        s_inv = np.array([1.0 / si if si > 1e-10 else 0.0 for si in s])
        U_pinv = V @ np.diag(s_inv) @ U_local.T
        
        self.U_pinv_bc = sc.broadcast(U_pinv)
        
        print(f"  CUR: C_df rows={self.C_df.count()}, U_pinv{U_pinv.shape}, r={r_actual}")
        
        return self

    def transform_df(self, spark, ratings_df):
        U_pinv = self.U_pinv_bc.value
        
        def apply_u_pinv(c_vector):
            c_arr = np.array(c_vector.toArray())
            embedding = c_arr @ U_pinv
            return Vectors.dense(embedding.tolist())
        
        transform_udf = F.udf(apply_u_pinv, VectorUDT())
        
        # Join ratings với C vectors
        samples = ratings_df.join(self.C_df, "user_idx") \
            .withColumn("embedding", transform_udf(F.col("c_vector"))) \
            .select("user_idx", "item_idx", "rating", "embedding")
        
        return samples


class RatingPredictor:
    def __init__(self, spark, n_items):
        self.spark = spark
        self.n_items = n_items
        self.model = None

    def prepare_samples_full(self, ratings_df):
        n_items = self.n_items
        
        user_profiles = ratings_df.groupBy("user_idx").agg(
            F.collect_list(F.struct("item_idx", "rating")).alias("all_ratings")
        )
        
        def build_profile_vector(all_ratings):
            vec = [0.0] * n_items
            for item_idx, rating in all_ratings:
                vec[item_idx] = rating
            return vec
        
        build_profile_udf = F.udf(build_profile_vector, ArrayType(DoubleType()))
        
        user_profiles = user_profiles.withColumn(
            "profile", build_profile_udf(F.col("all_ratings"))
        ).select("user_idx", "profile")
        
        samples = ratings_df.join(user_profiles, "user_idx")
        
        def to_feature_vector(profile):
            return Vectors.dense(profile)
        
        to_vec_udf = F.udf(to_feature_vector, VectorUDT())
        
        return samples.select(
            to_vec_udf(F.col("profile")).alias("features"),
            F.col("rating").alias("label")
        )

    def prepare_samples_cur(self, cur_model, ratings_df):
        samples = cur_model.transform_df(self.spark, ratings_df)
        
        return samples.select(
            F.col("embedding").alias("features"),
            F.col("rating").alias("label")
        )

    def train(self, train_df, test_df):
        train_df = train_df.cache()
        test_df = test_df.cache()
        
        lr = LinearRegression(
            featuresCol="features",
            labelCol="label",
            maxIter=100,
            regParam=0.01,
            solver="l-bfgs"
        )
        
        self.model = lr.fit(train_df)
        
        train_pred = self.model.transform(train_df)
        test_pred = self.model.transform(test_df)
        
        train_rmse = np.sqrt(train_pred.select(
            F.avg((F.col("label") - F.col("prediction")) ** 2)
        ).first()[0])
        
        test_rmse = np.sqrt(test_pred.select(
            F.avg((F.col("label") - F.col("prediction")) ** 2)
        ).first()[0])
        
        history = list(self.model.summary.objectiveHistory)
        if len(history) <= 1:
            history = [train_rmse ** 2] * 10
        
        train_df.unpersist()
        test_df.unpersist()
        
        return train_rmse, test_rmse, history


def plot_results(results, output_path='task03_results.png'):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    for key, data in results.items():
        if len(data['history']) > 1:
            ax1.plot(range(1, len(data['history']) + 1), data['history'],
                    label=key, marker='o', markersize=3)
    
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Loss (MSE)')
    ax1.set_title('Training Loss Over Iterations')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    models = list(results.keys())
    train_rmses = [results[m]['train_rmse'] for m in models]
    test_rmses = [results[m]['test_rmse'] for m in models]
    
    x = np.arange(len(models))
    width = 0.35
    
    ax2.bar(x - width/2, train_rmses, width, label='Train RMSE', alpha=0.8)
    ax2.bar(x + width/2, test_rmses, width, label='Test RMSE', alpha=0.8)
    ax2.set_xlabel('Model')
    ax2.set_ylabel('RMSE')
    ax2.set_title('Train vs Test RMSE')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=45, ha='right')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved to {output_path}")


def main():
    spark = SparkSession.builder \
        .appName("Task03_CUR_Distributed") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("ERROR")
    
    df = spark.read.csv("ratings2k.csv", header=True, inferSchema=True)
    
    # Create user/item indices (distributed)
    users_df = df.select("user").distinct().orderBy("user") \
        .withColumn("user_idx", F.monotonically_increasing_id().cast(IntegerType()))
    items_df = df.select("item").distinct().orderBy("item") \
        .withColumn("item_idx", F.monotonically_increasing_id().cast(IntegerType()))
    
    n_users = users_df.count()
    n_items = items_df.count()
    
    # Join to get indices (distributed)
    df = df.join(users_df, "user").join(items_df, "item") \
        .select("user_idx", "item_idx", "rating")
    
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    train_df = train_df.cache()
    test_df = test_df.cache()
    
    print(f"Users: {n_users}, Items: {n_items}")
    print(f"Train: {train_df.count()}, Test: {test_df.count()}")
    
    max_r = min(n_users, n_items) - 1
    r_values = [r for r in [10, 20, 50] if r < max_r]
    if not r_values:
        r_values = [max(1, max_r // 2)]
    
    print(f"r values: {r_values}\n")
    
    results = {}
    predictor = RatingPredictor(spark, n_items)
    
    # Full model
    print("Training Full model...")
    train_samples = predictor.prepare_samples_full(train_df)
    test_samples = predictor.prepare_samples_full(test_df)
    train_rmse, test_rmse, history = predictor.train(train_samples, test_samples)
    results['Full'] = {'train_rmse': train_rmse, 'test_rmse': test_rmse, 'history': history}
    print(f"Full: Train={train_rmse:.4f}, Test={test_rmse:.4f}\n")
    
    # CUR models
    for r in r_values:
        print(f"Training CUR-{r}...")
        
        cur = CURDecomposition(r)
        cur.fit(spark, train_df, n_users, n_items)
        
        train_samples = predictor.prepare_samples_cur(cur, train_df)
        test_samples = predictor.prepare_samples_cur(cur, test_df)
        train_rmse, test_rmse, history = predictor.train(train_samples, test_samples)
        
        results[f'CUR-{r}'] = {'train_rmse': train_rmse, 'test_rmse': test_rmse, 'history': history}
        print(f"CUR-{r}: Train={train_rmse:.4f}, Test={test_rmse:.4f}\n")
    
    plot_results(results)
    
    print("\nSummary:")
    for model, data in results.items():
        print(f"{model}: Train={data['train_rmse']:.4f}, Test={data['test_rmse']:.4f}")
    
    spark.stop()


if __name__ == "__main__":
    main()
