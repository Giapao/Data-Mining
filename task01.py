import heapq
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from scipy.spatial.distance import pdist, squareform


class AgglomerativeClustering:
    def __init__(self, data: np.ndarray):
        self.data = data
        self.n = len(data)
        # Tính toán khoảng cách Euclidean 
        self.point_dist = squareform(pdist(data, 'euclidean'))
        
        self.cluster_members = {i: [i] for i in range(self.n)}
        self.cluster_dist = {i: {} for i in range(self.n)}
        self.active = set(range(self.n))
        
        # Heap (priority queue) để lưu trữ (khoảng cách, cluster_id_1, cluster_id_2) 
        # và tìm cặp gần nhất hiệu quả
        self.heap = []
        for i in range(self.n):
            for j in range(i + 1, self.n):
                d = self.point_dist[i, j]
                self.cluster_dist[i][j] = d
                self.cluster_dist[j][i] = d
                heapq.heappush(self.heap, (d, i, j))
        
        self.avg_dist_history = []
        self.merge_diameter_history = []
        self.stale_count = 0

    def _get_diameter(self, members: list) -> float:
        if len(members) <= 1:
            return 0.0
        # np.max tìm giá trị lớn nhất  
        return np.max(self.point_dist[np.ix_(members, members)])

    def _get_avg_dist(self, members: list) -> float:
        if len(members) <= 1:
            return 0.0
        # Extract submatrix của khoảng cách
        sub = self.point_dist[np.ix_(members, members)]
        k = len(members)
        return np.sum(np.triu(sub, 1)) / (k * (k - 1) / 2)

    def _rebuild_heap(self):
        self.heap = []
        active_list = list(self.active)
        for i, c1 in enumerate(active_list):
            for c2 in active_list[i + 1:]:
                d = self.cluster_dist[c1].get(c2)
                if d is not None:
                    heapq.heappush(self.heap, (d, c1, c2))
        self.stale_count = 0

    def _find_nearest_pair(self) -> tuple:
        while self.heap:
            d, i, j = heapq.heappop(self.heap)
            
            if i not in self.active or j not in self.active:
                self.stale_count += 1
                continue
            
            current_dist = self.cluster_dist.get(i, {}).get(j)
            if current_dist is not None and abs(current_dist - d) < 1e-12:
                if self.stale_count > len(self.heap) * 0.5:
                    self._rebuild_heap()
                return i, j
            
            self.stale_count += 1
        
        return None, None

    def _merge_clusters(self, i: int, j: int, new_id: int) -> float:
        self.cluster_members[new_id] = self.cluster_members[i] + self.cluster_members[j]
        self.cluster_dist[new_id] = {}
        
        for k in self.active:
            if k != i and k != j:
                d_new = min(self.cluster_dist[i][k], self.cluster_dist[j][k])
                self.cluster_dist[new_id][k] = d_new
                self.cluster_dist[k][new_id] = d_new
                heapq.heappush(self.heap, (d_new, min(new_id, k), max(new_id, k)))
        
        self.active.discard(i)
        self.active.discard(j)
        self.active.add(new_id)
        
        merge_diameter = self._get_diameter(self.cluster_members[new_id])
        
        for k in list(self.cluster_dist.keys()):
            self.cluster_dist[k].pop(i, None)
            self.cluster_dist[k].pop(j, None)
        self.cluster_dist.pop(i, None)
        self.cluster_dist.pop(j, None)
        del self.cluster_members[i]
        del self.cluster_members[j]
        
        return merge_diameter

    def _compute_avg_dist(self):
        clusters = list(self.cluster_members.values())
        avg_vals = [self._get_avg_dist(m) for m in clusters if len(m) > 1]
        self.avg_dist_history.append(np.mean(avg_vals) if avg_vals else 0.0)

    def _detect_jump(self, warmup: int, threshold: float) -> bool:
        if len(self.merge_diameter_history) < warmup:
            return False
        curr = self.merge_diameter_history[-1]
        prev = self.merge_diameter_history[-2]
        return prev > 0 and (curr / prev) > threshold

    def fit(self, min_clusters: int = 2, warmup_ratio: float = 0.4, jump_threshold: float = 1.5):
        warmup = max(5, int(self.n * warmup_ratio))
        
        print(f"Starting: {len(self.active)} clusters")
        print(f"Warm-up: {warmup} iterations, Jump threshold: {jump_threshold}x")
        
        next_id = self.n
        
        while len(self.active) > min_clusters:
            i, j = self._find_nearest_pair()
            if i is None:
                break
            
            merge_diameter = self._merge_clusters(i, j, next_id)
            self.merge_diameter_history.append(merge_diameter)
            next_id += 1
            
            self._compute_avg_dist()
            
            if self._detect_jump(warmup, jump_threshold):
                prev = self.merge_diameter_history[-2]
                ratio = merge_diameter / prev
                print(f"\nJump detected at iteration {len(self.merge_diameter_history)}")
                print(f"Diameter: {prev:.2f} -> {merge_diameter:.2f} (ratio={ratio:.2f})")
                print(f"Stopping at {len(self.active)} clusters")
                break
            
            if len(self.active) % 10 == 0:
                print(f"Iter {len(self.merge_diameter_history)}: {len(self.active)} clusters, diameter={merge_diameter:.2f}")
        
        print(f"Final: {len(self.active)} clusters")
        return self

    def get_labels(self) -> np.ndarray:
        labels = np.zeros(self.n, dtype=int)
        for cid, members in enumerate(self.cluster_members.values()):
            for idx in members:
                labels[idx] = cid
        return labels

    def plot_avg_dist(self, path: str = 'avg_dist_chart.png'):
        plt.figure(figsize=(10, 6))
        plt.plot(self.avg_dist_history, 'b-', linewidth=1.5)
        plt.xlabel('Iteration')
        plt.ylabel('Average Pairwise Distance')
        plt.title('Average Distance Throughout Clustering')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Saved: {path}")

    def plot_diameter(self, path: str = 'diameter_chart.png'):
        plt.figure(figsize=(10, 6))
        plt.plot(self.merge_diameter_history, 'r-', linewidth=1.5)
        plt.xlabel('Iteration')
        plt.ylabel('Merge Cluster Diameter')
        plt.title('Merge Diameter Throughout Clustering')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Saved: {path}")

    def visualize_tsne(self, path: str = 'tsne_visualization.png'):
        labels = self.get_labels()
        perp = min(30, self.n - 1)
        embedded = TSNE(n_components=2, random_state=42, perplexity=perp).fit_transform(self.data)
        
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(embedded[:, 0], embedded[:, 1], c=labels, cmap='tab20', s=50, alpha=0.7)
        plt.colorbar(scatter, label='Cluster ID')
        plt.xlabel('t-SNE Dimension 1')
        plt.ylabel('t-SNE Dimension 2')
        plt.title(f't-SNE Visualization ({len(self.cluster_members)} clusters)')
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Saved: {path}")

    def print_summary(self):
        print("\nCluster summary:")
        clusters = sorted(self.cluster_members.values(), key=len, reverse=True)
        for i, members in enumerate(clusters):
            print(f"  Cluster {i}: {len(members)} users, diameter={self._get_diameter(members):.2f}")


def load_ratings(filepath: str) -> tuple:
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} ratings")
    
    cols = df.columns.tolist()
    user_col = 'user' if 'user' in cols else cols[1]
    item_col = 'item' if 'item' in cols else cols[2]
    rating_col = 'rating' if 'rating' in cols else cols[3]
    
    user_item = df.pivot_table(index=user_col, columns=item_col, values=rating_col, fill_value=0)
    print(f"Matrix: {user_item.shape[0]} users x {user_item.shape[1]} items")
    
    return user_item.values, user_item.index.tolist()


def main():
    data, user_ids = load_ratings('ratings2k.csv')
    
    model = AgglomerativeClustering(data)
    model.fit(min_clusters=2, warmup_ratio=0.4, jump_threshold=1.5)
    
    model.plot_avg_dist()
    model.plot_diameter()
    model.visualize_tsne()
    model.print_summary()


if __name__ == '__main__':
    main()