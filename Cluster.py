import numpy as np
from sklearn.cluster import KMeans
from sklearn.cluster import DBSCAN
from scipy.spatial import distance
import matplotlib.pyplot as plt


class ClusterEnv:
    def __init__(self, K, T, S, V, R):

        # 随机生成100个点
        self.X = np.random.randint(0, 100, (100, 2))

        # 设置聚类参数
        self.K = K  # 簇的个数
        self.T = T  # 迭代次数上限
        self.S = S  # 初始簇内方差阈值
        self.V = V  # 最小样本数阈值
        self.R = R  # 通信范围

    # 定义ISODATA算法函数
    def isodata(self):
        # 初始化聚类中心
        km = KMeans(n_clusters=self.K)
        km.fit(self.X)
        centers = km.cluster_centers_

        # 初始化每个样本的簇标签和簇内方差
        labels = km.labels_
        distances = np.zeros_like(labels, dtype=np.float64)

        # 迭代聚类过程
        for t in range(self.T):
            # 合并簇内方差小于阈值的簇
            for k in range(self.K):
                idx = (labels == self.K)
                if idx.sum() > 1 and distances[idx].var() < self.S:
                    centers[k] = self.X[idx].mean(axis=0)
                    labels[idx] = k
                    distances[idx] = np.linalg.norm(self.X[idx] - centers[k], axis=1)

            # 将样本数量小于阈值的簇进行合并
            if self.K > 1 and (labels.shape[0] - labels.sum()) / self.K > self.V:
                idx = np.argsort(distances.sum(axis=1))[:self.K - 1]
                k1, k2 = idx[0], idx[1]
                labels[labels == k2] = k1
                centers[k1] = self.X[labels == k1].mean(axis=0)
                centers[k2] = self.X[labels == k2].mean(axis=0)
                distances[labels == k1] = np.linalg.norm(self.X[labels == k1] - centers[k1], axis=1)
                distances[labels == k2] = np.linalg.norm(self.X[labels == k2] - centers[k2], axis=1)

            # 更新聚类中心和样本的簇标签和簇内方差
            km.cluster_centers_ = centers
            labels = km.predict(self.X)
            distances = np.linalg.norm(self.X - centers[labels], axis=1)

        return centers, labels

    # 定义KMeans算法函数
    def kmeans(self):
        # 初始化聚类中心
        km = KMeans(n_clusters=self.K)
        km.fit(self.X)
        centers = km.cluster_centers_

        # 初始化每个样本的簇标签和簇内距离平方和
        labels = km.labels_
        # distances = km.inertia_

        # 迭代聚类过程
        for t in range(self.T):
            # 限制簇的半径为R
            for k in range(self.K):
                dist = distance.cdist(self.X[labels == k], [centers[k]])
                idx = (dist <= self.R)[:, 0]
                if idx.sum() > 0:
                    centers[k] = self.X[labels == k][idx].mean(axis=0)

            # 更新聚类中心和样本的簇标签和簇内距离平方和
            km.cluster_centers_ = centers
            labels = km.predict(self.X)
            # distances = km.inertia_

            # 重新计算聚类中心
            for k in range(self.K):
                centers[k] = self.X[labels == k].mean(axis=0)

        return centers, labels

    # Define DBSCAN algorithm function
    def dbscan(self, eps, min_samples):
        # Create DBSCAN object with specified parameters
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)

        # Fit the data to the DBSCAN model and get the labels
        dbscan.fit(self.X)
        labels = dbscan.labels_

        # Get the number of clusters and noise points
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)

        # Print the number of clusters and noise points
        print('Estimated number of clusters: %d' % n_clusters)
        print('Estimated number of noise points: %d' % n_noise)

        return labels

    # 计算簇的最大半径
    def cluster_radius(self, cluster_center, cluster_samples):
        # 计算簇中每个样本到簇中心的距离
        radius = np.linalg.norm(cluster_samples - cluster_center, axis=1)
        # 返回最大距离作为簇的半径
        return np.max(radius)

    # 计算聚类中心之间的距离矩阵
    def distance_matrix(self, points):
        n = points.shape[0]
        distances = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                dist = np.linalg.norm(points[i] - points[j])
                distances[i, j] = dist
                distances[j, i] = dist
        return distances

    # 绘制图表
    def paint_two(self, centers, labels):
        # 使用Set1颜色映射生成颜色列表
        colors = plt.cm.Set1(np.linspace(0, 1, len(np.unique(labels))))

        # 绘制散点图
        for i, label in enumerate(np.unique(labels)):
            plt.scatter(self.X[labels == label, 0], self.X[labels == label, 1], color=colors[i], label='Cluster ' + str(label))
        for center in centers:
            plt.scatter(center[0], center[1], marker='*', s=200, c='black')
        plt.legend()
        plt.show()

    def paint_one(self, labels):
        # 使用Set1颜色映射生成颜色列表
        colors = plt.cm.Set1(np.linspace(0, 1, len(np.unique(labels))))

        # 绘制散点图
        for i, label in enumerate(np.unique(labels)):
            plt.scatter(self.X[labels == label, 0], self.X[labels == label, 1], color=colors[i], label='Cluster ' + str(label))
        plt.legend()
        plt.show()


# if __name__ == '__main__':
#     # 运行ISODATA算法
#     env = ClusterEnv(5, 1000, 10, 1, 5)
#     centers, labels = env.isodata()
#     distances = env.distance_matrix(centers)
#     # K-means
#     # centers, labels = kmeans(X, K, T)
#     # centers, labels = dbscan(X, R, V)
#     centers = centers.astype(int)  # 把聚类中心点的数据类型从float变成int，损失精度
#     env.paint_two(centers, labels)
#     # DBSCAN
#     # labels = dbscan(X, eps=8, min_samples=3)
#     # paint(labels)
