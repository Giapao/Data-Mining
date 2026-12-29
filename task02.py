from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.ml.feature import MinHashLSH, CountVectorizer
import numpy as np
import matplotlib.pyplot as plt


class CollaborativeFilteringLSH:
    def __init__(self, num_hash_tables=5, threshold=0.9, shrinkage_alpha=10):
        """
        Khởi tạo mô hình.
        :param num_hash_tables: Số lượng bảng băm cho MinHash (càng nhiều càng chính xác nhưng chậm hơn).
        :param threshold: Ngưỡng Jaccard Distance. 0.9 nghĩa là chấp nhận các cặp có độ khác biệt <= 0.9.
        :param shrinkage_alpha: Hệ số co (regularization) cho Pearson correlation để giảm nhiễu khi số lượng item chung ít.
        """
        self.num_hash_tables = num_hash_tables
        self.threshold = threshold
        self.shrinkage_alpha = shrinkage_alpha
        self.mh_lsh = MinHashLSH(inputCol="features", outputCol="hashes",
                                  numHashTables=num_hash_tables)
        self.model = None
        self.user_features = None
        self.ratings_df = None
        self.user_means = None
        self.global_mean = 3.0
        self.similarity_df = None

    def preprocess_data(self, df):
        """
        Bước 1: Xử lý dữ liệu thô thành dạng vector để đưa vào MinHash.
        """
        # Cache lại dataframe gốc để tái sử dụng
        self.ratings_df = df.select("user", "item", "rating").cache()

        # Tính trung bình cộng toàn cục (dùng để điền khuyết cho user mới)
        self.global_mean = df.agg(F.avg("rating")).first()[0]

        # Tính điểm đánh giá trung bình của từng user (dùng để chuẩn hóa Pearson)
        self.user_means = df.groupBy("user").agg(
            F.avg("rating").alias("user_mean")
        ).cache()

        # Gom tất cả item mà 1 user đã đánh giá vào 1 list
        user_items = df.groupBy("user").agg(
            F.collect_list(F.col("item").cast("string")).alias("items")
        )
        
        # CountVectorizer chuyển list item thành vector nhị phân (0/1).
        # binary=True: Chỉ quan tâm user có đánh giá hay không, không quan tâm điểm số lúc này.
        cv = CountVectorizer(inputCol="items", outputCol="features",
                            binary=True, minDF=1.0)
        cv_model = cv.fit(user_items)
        self.user_features = cv_model.transform(user_items).cache()
        
        return self.user_features

    def fit(self, user_features):
        """
        Bước 2: Huấn luyện mô hình LSH và tính toán ma trận tương đồng.
        """
        self.model = self.mh_lsh.fit(user_features)
        self._compute_all_similarities()
        return self

    def _compute_all_similarities(self):
        """
        Logic cốt lõi: Tìm cặp user tương đồng và tính Pearson Correlation.
        """
        # 1. Dùng LSH để tìm các cặp ứng viên (Candidates) có Jaccard Distance < threshold.
        # filter(userA < userB) để tránh tính trùng lặp (A,B) và (B,A).
        candidates = self.model.approxSimilarityJoin(
            self.user_features, self.user_features, self.threshold, distCol="jaccard_dist"
        ).filter(F.col("datasetA.user") < F.col("datasetB.user")) \
         .select(
            F.col("datasetA.user").alias("user_a"),
            F.col("datasetB.user").alias("user_b")
        )

        # Chuẩn bị dữ liệu rating cho việc join
        ratings_a = self.ratings_df.select(
            F.col("user").alias("ra_user"),
            F.col("item").alias("ra_item"),
            F.col("rating").alias("rating_a")
        )
        
        ratings_b = self.ratings_df.select(
            F.col("user").alias("rb_user"),
            F.col("item").alias("rb_item"),
            F.col("rating").alias("rating_b")
        )
        
        # 2. Tìm các item chung (co-rated items) giữa user_a và user_b
        co_rated = candidates \
            .join(ratings_a, F.col("user_a") == F.col("ra_user")) \
            .join(ratings_b, (F.col("user_b") == F.col("rb_user")) & 
                            (F.col("ra_item") == F.col("rb_item"))) \
            .select("user_a", "user_b", "ra_item", "rating_a", "rating_b")
        
        # Lấy trung bình đánh giá của user a và user b
        means_a = self.user_means.select(
            F.col("user").alias("ma_user"),
            F.col("user_mean").alias("mean_a")
        )
        means_b = self.user_means.select(
            F.col("user").alias("mb_user"),
            F.col("user_mean").alias("mean_b")
        )
        
        # 3. Tính độ lệch (deviation) so với trung bình: (r - r_mean)
        co_rated = co_rated \
            .join(means_a, F.col("user_a") == F.col("ma_user")) \
            .join(means_b, F.col("user_b") == F.col("mb_user")) \
            .select("user_a", "user_b", "rating_a", "rating_b", "mean_a", "mean_b")
        
        co_rated = co_rated \
            .withColumn("dev_a", F.col("rating_a") - F.col("mean_a")) \
            .withColumn("dev_b", F.col("rating_b") - F.col("mean_b"))
        
        # 4. Tính tử số và mẫu số cho công thức Pearson
        pearson = co_rated.groupBy("user_a", "user_b").agg(
            F.sum(F.col("dev_a") * F.col("dev_b")).alias("num"),
            F.sqrt(F.sum(F.col("dev_a") ** 2)).alias("den_a"),
            F.sqrt(F.sum(F.col("dev_b") ** 2)).alias("den_b"),
            F.count("*").alias("co_count")
        )
        # 5. Tính Pearson có áp dụng Shrinkage (Regularized Pearson)        
        # Shrinkage: pearson / (1 + alpha / co_count)
        pearson = pearson.filter(F.col("co_count") >= 2) \
            .withColumn("raw_pearson",
                F.when((F.col("den_a") > 0) & (F.col("den_b") > 0),
                       F.col("num") / (F.col("den_a") * F.col("den_b")))
                .otherwise(0.0)
            ).withColumn("pearson",
                F.col("raw_pearson") / (1 + self.shrinkage_alpha / F.col("co_count"))
            ).filter(F.abs(F.col("pearson")) > 0.05) \
            .select("user_a", "user_b", "pearson")
        
        # Tạo chiều ngược lại (B, A) vì độ tương đồng là 2 chiều
        sim_ba = pearson.select(
            F.col("user_b").alias("user_a"),
            F.col("user_a").alias("user_b"),
            F.col("pearson")
        )
        
        # Union lại để có bảng tra cứu đầy đủ: user -> [list neighbor]
        self.similarity_df = pearson.union(sim_ba).cache()
        
        print(f"Total similarity pairs: {self.similarity_df.count()}")

    def predict_all(self, test_df, n=10):
        """
        Bước 3: Dự đoán rating cho tập test dựa trên N user tương đồng nhất.
        """
        test_data = test_df.select(
            F.col("user").alias("test_user"),
            F.col("item").alias("test_item"),
            F.col("rating").alias("actual")
        )
        
        sim_renamed = self.similarity_df.select(
            F.col("user_a").alias("sim_user_a"),
            F.col("user_b").alias("sim_user_b"),
            F.col("pearson")
        )
        
        # Tìm tất cả user tương đồng với user trong tập test
        neighbors = test_data.join(sim_renamed, F.col("test_user") == F.col("sim_user_a"))
        
        # Dùng Window function để chỉ lấy Top N user có độ tương đồng (tuyệt đối) cao nhất
        window = Window.partitionBy("test_user", "test_item").orderBy(F.abs(F.col("pearson")).desc())
        
        neighbors = neighbors \
            .withColumn("rank", F.row_number().over(window)) \
            .filter(F.col("rank") <= n)
        
        # Lấy rating của các neighbor cho item cần dự đoán
        nb_ratings = self.ratings_df.select(
            F.col("user").alias("nb_user"),
            F.col("item").alias("nb_item"),
            F.col("rating").alias("nb_rating")
        )
        
        neighbor_ratings = neighbors.join(
            nb_ratings,
            (F.col("sim_user_b") == F.col("nb_user")) & 
            (F.col("test_item") == F.col("nb_item"))
        )
        
        # Lấy trung bình rating của hàng xóm để chuẩn hóa
        nb_means = self.user_means.select(
            F.col("user").alias("nbm_user"),
            F.col("user_mean").alias("nb_mean")
        )
        
        neighbor_ratings = neighbor_ratings.join(
            nb_means, F.col("sim_user_b") == F.col("nbm_user")
        )
        
        # Tính tử số dự đoán: Similarity * (Rating_Neighbor - Mean_Neighbor)
        neighbor_ratings = neighbor_ratings.withColumn(
            "weighted_dev",
            F.col("pearson") * (F.col("nb_rating") - F.col("nb_mean"))
        )
        
        # Gom nhóm theo user-item cần dự đoán để tính tổng
        predictions = neighbor_ratings.groupBy("test_user", "test_item", "actual").agg(
            F.sum("weighted_dev").alias("sum_weighted"),
            F.sum(F.abs("pearson")).alias("sum_sim")
        )
        
        # Lấy trung bình rating của user cần dự đoán
        test_means = self.user_means.select(
            F.col("user").alias("tm_user"),
            F.col("user_mean").alias("test_mean")
        )
        predictions = predictions.join(test_means, F.col("test_user") == F.col("tm_user"))
        
        # Công thức dự đoán cuối cùng: Mean_User + (Sum(Sim * Dev) / Sum(|Sim|))
        predictions = predictions.withColumn(
            "predicted",
            F.when(F.col("sum_sim") > 0,
                   F.col("test_mean") + F.col("sum_weighted") / F.col("sum_sim"))
            .otherwise(F.col("test_mean")) # Nếu không có neighbor nào, dùng mean của user
        ).select(
            F.col("test_user").alias("user"),
            F.col("test_item").alias("item"),
            "actual",
            "predicted"
        )
        
        # Xử lý Cold-start: Những cặp (user, item) trong test không tìm thấy bất kỳ neighbor nào
        predicted_pairs = predictions.select(
            F.col("user").alias("pred_user"),
            F.col("item").alias("pred_item")
        )
        
        # Left-anti join để tìm những dòng chưa được dự đoán
        no_prediction = test_data.join(
            predicted_pairs,
            (F.col("test_user") == F.col("pred_user")) & 
            (F.col("test_item") == F.col("pred_item")),
            "left_anti"
        ).select(
            F.col("test_user").alias("user"),
            F.col("test_item").alias("item"),
            "actual",
            F.lit(self.global_mean).alias("predicted") # Điền bằng trung bình toàn cục
        )
        
        return predictions.union(no_prediction)


class Evaluator:
    @staticmethod
    def compute_rmse(predictions_df):
        # Tính Root Mean Square Error
        return predictions_df.withColumn(
            "squared_error", (F.col("predicted") - F.col("actual")) ** 2
        ).agg(F.sqrt(F.avg("squared_error"))).first()[0]

    @staticmethod
    def evaluate_model(cf_model, test_df, n_values):
        # Chạy vòng lặp kiểm thử với các giá trị N khác nhau
        results = {}
        for n in n_values:
            print(f"Evaluating N={n}...")
            predictions = cf_model.predict_all(test_df, n)
            rmse = Evaluator.compute_rmse(predictions)
            results[n] = rmse
            print(f"N={n}, RMSE={rmse:.4f}")
        return results


def plot_results(results, output_path='rmse_comparison.png'):
    n_values = sorted(results.keys())
    rmse_values = [results[n] for n in n_values]
    
    plt.figure(figsize=(10, 6))
    plt.bar(n_values, rmse_values, color='steelblue', alpha=0.8)
    plt.xlabel('Number of Similar Users (N)', fontsize=12)
    plt.ylabel('RMSE', fontsize=12)
    plt.title('RMSE vs Number of Similar Users', fontsize=14)
    plt.grid(axis='y', alpha=0.3)
    
    for n, rmse in zip(n_values, rmse_values):
        plt.text(n, rmse + 0.01, f'{rmse:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Chart saved to {output_path}")


def main():
    spark = SparkSession.builder \
        .appName("CollaborativeFiltering") \
        .master("local[*]") \
        .config("spark.driver.memory", "4g") \
        .getOrCreate()
    
    spark.sparkContext.setLogLevel("ERROR")
    
    df = spark.read.csv("ratings2k.csv", header=True, inferSchema=True)
    
    print(f"Total: {df.count()}, Users: {df.select('user').distinct().count()}, Items: {df.select('item').distinct().count()}")
    
    # Chia tập train/test
    train_df, test_df = df.randomSplit([0.8, 0.2], seed=42)
    # Cache test_df và giới hạn số lượng để chạy thử nghiệm
    test_df = test_df.limit(200).cache()
    print(f"Train: {train_df.count()}, Test: {test_df.count()}")
    
    # Khởi tạo và huấn luyện mô hình
    cf_model = CollaborativeFilteringLSH(
        num_hash_tables=5, 
        threshold=0.9,
        shrinkage_alpha=10
    )
    user_features = cf_model.preprocess_data(train_df)
    cf_model.fit(user_features)
    
    # Thực nghiệm với các giá trị N khác nhau
    n_values = [5, 10, 15, 20, 30, 50]
    results = Evaluator.evaluate_model(cf_model, test_df, n_values)
    
    plot_results(results)
    
    for n in sorted(results.keys()):
        print(f"N={n:2d}: RMSE={results[n]:.4f}")
    
    spark.stop()


if __name__ == "__main__":
    main()