"""
RANDOM FORESTS
==============

1. WHAT IS A RANDOM FOREST?
----------------------------
A Random Forest is an ensemble learning method that builds multiple decision
trees during training and outputs the mode of their predictions (classification)
or mean prediction (regression).

It combines two powerful ideas:
- Bagging (Bootstrap Aggregating): each tree is trained on a random sample of
  the training data with replacement.
- Feature Randomness: at each split, only a random subset of features is considered.

In AI Engineering:
- Robust, high-performance model for tabular data.
- Less prone to overfitting than single decision trees.
- Provides feature importance estimates.
- Used in fraud detection, recommendation systems, and many Kaggle competitions.

2. CORE CONCEPTS
----------------
A. Bootstrap Sampling
   Each tree sees a random subset of the training data, sampled with replacement.
   Some samples may appear multiple times, others not at all.

B. Aggregating Predictions
   - Classification: majority vote across trees.
   - Regression: average of tree predictions.

C. Feature Subspacing
   At each split, only a subset of features is considered. This decorrelates the
trees and reduces variance.

D. Out-of-Bag (OOB) Error
   Samples not selected for a tree can be used to estimate its performance without
a separate validation set.

E. Bias-Variance Perspective
   - Single deep tree: low bias, high variance (overfits).
   - Random forest: reduces variance by averaging many trees.

3. CODE IMPLEMENTATION
----------------------
A simplified random forest classifier built on the decision tree implementation.
"""

import random
from collections import Counter
from typing import List, Any

# Reuse the decision tree code from DecisionTrees.py by inlining key functions.


def entropy(labels: List[int]) -> float:
    import math
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    return -sum((count / n) * math.log2(count / n) for count in counts.values())


def information_gain(labels: List[int], subsets: List[List[int]]) -> float:
    n = len(labels)
    base_entropy = entropy(labels)
    weighted_entropy = sum((len(s) / n) * entropy(s) for s in subsets)
    return base_entropy - weighted_entropy


class TreeNode:
    def __init__(self, predicted_class=None, feature_index=None, value=None, true_branch=None, false_branch=None):
        self.predicted_class = predicted_class
        self.feature_index = feature_index
        self.value = value
        self.true_branch = true_branch
        self.false_branch = false_branch


def build_tree(
    X: List[List[Any]], y: List[int], feature_names: List[str], max_features: int, depth: int = 0, max_depth: int = 3
) -> TreeNode:
    """Build a decision tree considering only a random subset of features at each split."""
    if len(set(y)) == 1:
        return TreeNode(predicted_class=y[0])
    if not X or depth >= max_depth:
        return TreeNode(predicted_class=Counter(y).most_common(1)[0][0])

    n_features = len(X[0])
    # Random subset of features
    feature_indices = random.sample(range(n_features), min(max_features, n_features))

    best_gain = -1
    best_feature = None
    best_value = None

    for feature_index in feature_indices:
        unique_values = set(row[feature_index] for row in X)
        for value in unique_values:
            true_y = [yi for xi, yi in zip(X, y) if xi[feature_index] == value]
            false_y = [yi for xi, yi in zip(X, y) if xi[feature_index] != value]
            if not true_y or not false_y:
                continue
            gain = information_gain(y, [true_y, false_y])
            if gain > best_gain:
                best_gain = gain
                best_feature = feature_index
                best_value = value

    if best_gain <= 0 or best_feature is None:
        return TreeNode(predicted_class=Counter(y).most_common(1)[0][0])

    true_X = [xi for xi in X if xi[best_feature] == best_value]
    true_y = [yi for xi, yi in zip(X, y) if xi[best_feature] == best_value]
    false_X = [xi for xi in X if xi[best_feature] != best_value]
    false_y = [yi for xi, yi in zip(X, y) if xi[best_feature] != best_value]

    true_branch = build_tree(true_X, true_y, feature_names, max_features, depth + 1, max_depth)
    false_branch = build_tree(false_X, false_y, feature_names, max_features, depth + 1, max_depth)

    return TreeNode(feature_index=best_feature, value=best_value, true_branch=true_branch, false_branch=false_branch)


def predict_tree(node: TreeNode, x: List[Any]) -> int:
    if node.predicted_class is not None:
        return node.predicted_class
    if x[node.feature_index] == node.value:
        return predict_tree(node.true_branch, x)
    return predict_tree(node.false_branch, x)


# ---------------------------------------------------------------------------
# Random Forest Classifier
# ---------------------------------------------------------------------------
class SimpleRandomForest:
    def __init__(self, n_trees: int = 10, max_features: int = 2, max_depth: int = 3, sample_ratio: float = 0.8):
        self.n_trees = n_trees
        self.max_features = max_features
        self.max_depth = max_depth
        self.sample_ratio = sample_ratio
        self.trees: List[TreeNode] = []
        self.feature_names: List[str] = []

    def fit(self, X: List[List[Any]], y: List[int], feature_names: List[str]):
        """Train the random forest."""
        self.feature_names = feature_names
        n_samples = len(X)
        sample_size = max(1, int(self.sample_ratio * n_samples))

        for _ in range(self.n_trees):
            indices = [random.randint(0, n_samples - 1) for _ in range(sample_size)]
            X_sample = [X[i] for i in indices]
            y_sample = [y[i] for i in indices]
            tree = build_tree(X_sample, y_sample, feature_names, self.max_features, max_depth=self.max_depth)
            self.trees.append(tree)

    def predict(self, X: List[List[Any]]) -> List[int]:
        """Predict using majority vote."""
        predictions = []
        for x in X:
            votes = [predict_tree(tree, x) for tree in self.trees]
            predictions.append(Counter(votes).most_common(1)[0][0])
        return predictions


# ---------------------------------------------------------------------------
# Demo: Loan approval prediction
# ---------------------------------------------------------------------------
def demo_random_forest():
    """
    Predict loan approval based on income bracket, credit score, and employment.
    """
    random.seed(42)

    feature_names = ["Income", "Credit", "Employed"]
    X = [
        ["Low", "Bad", "No"],
        ["Low", "Good", "Yes"],
        ["Medium", "Bad", "Yes"],
        ["Medium", "Good", "No"],
        ["High", "Bad", "Yes"],
        ["High", "Good", "Yes"],
        ["Medium", "Good", "Yes"],
        ["Low", "Bad", "No"],
        ["High", "Bad", "No"],
        ["Medium", "Bad", "No"],
    ]
    y = [0, 1, 1, 0, 1, 1, 1, 0, 0, 0]  # 1 = approved

    # Train a single decision tree for comparison
    single_tree = build_tree(X, y, feature_names, max_features=len(feature_names), max_depth=3)
    single_preds = [predict_tree(single_tree, x) for x in X]
    single_acc = sum(p == t for p, t in zip(single_preds, y)) / len(y)

    # Train random forest
    rf = SimpleRandomForest(n_trees=20, max_features=2, max_depth=3, sample_ratio=0.8)
    rf.fit(X, y, feature_names)
    rf_preds = rf.predict(X)
    rf_acc = sum(p == t for p, t in zip(rf_preds, y)) / len(y)

    print("Random Forest Demo: Loan Approval")
    print(f"  Single tree accuracy: {single_acc:.2%}")
    print(f"  Random forest accuracy: {rf_acc:.2%}")

    # Test on a new sample
    new_sample = [["High", "Good", "Yes"]]
    print(f"  Prediction for {new_sample[0]}: {'Approved' if rf.predict(new_sample)[0] == 1 else 'Rejected'}")


# ---------------------------------------------------------------------------
# Demo: Bootstrap sampling
# ---------------------------------------------------------------------------
def demo_bootstrap():
    """Show that bootstrap samples are drawn with replacement."""
    data = list(range(1, 11))
    n = len(data)
    sample = [random.choice(data) for _ in range(n)]
    unique = set(sample)

    print("\nBootstrap Sampling Demo")
    print(f"  Original: {data}")
    print(f"  Bootstrap sample: {sorted(sample)}")
    print(f"  Unique values in sample: {sorted(unique)}")
    print(f"  OOB (out-of-bag) values: {sorted(set(data) - unique)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    random.seed(42)
    demo_bootstrap()
    demo_random_forest()
