"""
K-MEANS CLUSTERING
==================

1. WHAT IS K-MEANS?
-------------------
K-means is an unsupervised learning algorithm that partitions data into k
clusters by minimising the within-cluster sum of squared distances (WCSS).

It is one of the simplest and most widely used clustering algorithms.

In AI Engineering:
- Customer segmentation for targeted marketing.
- Image compression (colour quantisation).
- Anomaly detection and data preprocessing.
- Initialising Gaussian Mixture Models.

2. CORE CONCEPTS
----------------
A. Cluster Centroid
   The mean position of all points in a cluster.

B. Lloyd's Algorithm (iterative)
   1. Initialise k centroids randomly.
   2. Assign each point to the nearest centroid.
   3. Recompute centroids as the mean of assigned points.
   4. Repeat steps 2-3 until convergence or max iterations.

C. Within-Cluster Sum of Squares (WCSS)
   WCSS = Σ ||x_i - μ_c(i)||^2
   K-means tries to minimise this.

D. Choosing K
   - Elbow method: plot WCSS vs k and look for an "elbow".
   - Silhouette score, domain knowledge, business constraints.

E. Limitations
   - Assumes spherical, equally-sized clusters.
   - Sensitive to initial centroid placement (solution: K-means++).
   - Requires specifying k in advance.

3. CODE IMPLEMENTATION
----------------------
Pure Python implementation of K-means.
"""

import math
import random
from typing import List, Tuple


# ---------------------------------------------------------------------------
# K-Means implementation
# ---------------------------------------------------------------------------
def euclidean_distance(a: List[float], b: List[float]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def mean_point(points: List[List[float]]) -> List[float]:
    """Compute the element-wise mean of a list of points."""
    if not points:
        return []
    n_dims = len(points[0])
    return [sum(p[i] for p in points) / len(points) for i in range(n_dims)]


def initialise_centroids(X: List[List[float]], k: int) -> List[List[float]]:
    """Randomly select k distinct points as initial centroids."""
    random.seed(42)
    return [list(point) for point in random.sample(X, k)]


def assign_clusters(X: List[List[float]], centroids: List[List[float]]) -> List[int]:
    """Assign each point to the nearest centroid."""
    return [min(range(len(centroids)), key=lambda i: euclidean_distance(x, centroids[i])) for x in X]


def compute_wcss(X: List[List[float]], labels: List[int], centroids: List[List[float]]) -> float:
    """Compute within-cluster sum of squares."""
    return sum(euclidean_distance(x, centroids[label]) ** 2 for x, label in zip(X, labels))


def fit_kmeans(
    X: List[List[float]], k: int, max_iterations: int = 100, initial_centroids: List[List[float]] = None
) -> Tuple[List[List[float]], List[int], float]:
    """
    Run K-means clustering. Return (centroids, labels, final WCSS).
    If initial_centroids is provided, use it; otherwise randomly initialise.
    """
    centroids = initial_centroids if initial_centroids else initialise_centroids(X, k)

    for _ in range(max_iterations):
        labels = assign_clusters(X, centroids)

        # Update centroids
        new_centroids = []
        for i in range(k):
            cluster_points = [x for x, label in zip(X, labels) if label == i]
            if cluster_points:
                new_centroids.append(mean_point(cluster_points))
            else:
                # Empty cluster: reinitialise randomly
                new_centroids.append(random.choice(X))

        # Check convergence
        if new_centroids == centroids:
            break
        centroids = new_centroids

    final_labels = assign_clusters(X, centroids)
    wcss = compute_wcss(X, final_labels, centroids)
    return centroids, final_labels, wcss


# ---------------------------------------------------------------------------
# Demo: Cluster 2D points
# ---------------------------------------------------------------------------
def demo_simple_clustering():
    """Cluster clearly separated 2D groups of points."""
    random.seed(42)
    X = []
    # Cluster 1 around (2, 2)
    for _ in range(20):
        X.append([random.gauss(2, 0.4), random.gauss(2, 0.4)])
    # Cluster 2 around (8, 8)
    for _ in range(20):
        X.append([random.gauss(8, 0.4), random.gauss(8, 0.4)])
    # Cluster 3 around (2, 12)
    for _ in range(20):
        X.append([random.gauss(2, 0.4), random.gauss(12, 0.4)])

    k = 3
    # Use deterministic initial centroids near expected clusters for clear demo output
    initial_centroids = [[2.0, 2.0], [8.0, 8.0], [2.0, 12.0]]
    centroids, labels, wcss = fit_kmeans(X, k, initial_centroids=initial_centroids)

    print("K-Means Demo (2D clustering)")
    print(f"  Initial centroids: {initial_centroids}")
    print(f"  Final centroids: {[[round(c, 2) for c in centroid] for centroid in centroids]}")
    print(f"  WCSS: {wcss:.4f}")
    print(f"  Points per cluster: cluster 0={labels.count(0)}, cluster 1={labels.count(1)}, cluster 2={labels.count(2)}")


# ---------------------------------------------------------------------------
# Demo: Elbow method
# ---------------------------------------------------------------------------
def demo_elbow_method():
    """Run K-means for k=1 to 6 and show WCSS decreasing."""
    random.seed(1)
    X = []
    for _ in range(25):
        X.append([random.gauss(2, 0.4), random.gauss(2, 0.4)])
    for _ in range(25):
        X.append([random.gauss(8, 0.4), random.gauss(8, 0.4)])
    for _ in range(25):
        X.append([random.gauss(2, 0.4), random.gauss(12, 0.4)])

    print("\nElbow Method")
    print(f"{'K':>3} | {'WCSS':>10}")
    print("-" * 18)
    for k in range(1, 7):
        if k <= 3:
            # Seed centroids from expected cluster centres for k=1,2,3
            initial = [[2.0, 2.0], [8.0, 8.0], [2.0, 12.0]][:k]
        else:
            initial = None
        _, _, wcss = fit_kmeans(X, k, initial_centroids=initial)
        print(f"{k:>3} | {wcss:>10.4f}")


# ---------------------------------------------------------------------------
# Demo: K-means for colour quantisation concept
# ---------------------------------------------------------------------------
def demo_colour_quantisation():
    """
    Conceptual demo: represent 5 colours using 2 cluster centroids.
    Each colour is a 3D RGB vector.
    """
    colours = [
        [255, 0, 0], [250, 5, 5], [245, 10, 10],     # reds
        [0, 0, 255], [5, 5, 250], [10, 10, 245],     # blues
        [255, 255, 0],                               # yellow
    ]

    centroids, labels, wcss = fit_kmeans(colours, k=2)
    print("\nColour Quantisation Concept")
    print(f"  Original colours: {colours}")
    print(f"  Quantised palette (centroids): {[[int(c) for c in centroid] for centroid in centroids]}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)
    demo_simple_clustering()
    demo_elbow_method()
    demo_colour_quantisation()
