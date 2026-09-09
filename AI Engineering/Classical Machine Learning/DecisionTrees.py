"""
DECISION TREES
==============

1. WHAT IS A DECISION TREE?
---------------------------
A decision tree is a flowchart-like model that splits data into subsets based on
feature values, aiming to create homogeneous groups with respect to the target
variable. It can be used for both classification and regression.

In AI Engineering:
- Highly interpretable models; easy to visualise and explain.
- Used as building blocks for Random Forests and Gradient Boosting Machines.
- Handles non-linear relationships without feature engineering.

2. CORE CONCEPTS
----------------
A. Nodes
   - Root node: the entire dataset.
   - Internal nodes: decision rules on a feature.
   - Leaf nodes: final prediction.

B. Splitting Criteria
   - Classification: Gini impurity or Entropy (Information Gain).
   - Regression: Mean Squared Error (variance reduction).

C. Entropy
   Measures disorder/uncertainty in a set:
        H(S) = -Σ p_i * log2(p_i)

D. Information Gain
   Reduction in entropy after a split:
        IG(S, A) = H(S) - Σ (|S_v| / |S|) * H(S_v)

E. Gini Impurity
   Measures probability of misclassifying a randomly chosen element:
        Gini(S) = 1 - Σ p_i^2

F. Overfitting
   Trees can grow too deep and memorise training data. This is addressed by
   limiting depth, minimum samples per leaf, and pruning.

3. CODE IMPLEMENTATION
----------------------
A simple ID3-like classification tree for discrete features, implemented manually.
"""

import math
from collections import Counter
from typing import List, Dict, Any


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def entropy(labels: List[int]) -> float:
    """Compute Shannon entropy of a list of class labels."""
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    return -sum((count / n) * math.log2(count / n) for count in counts.values())


def information_gain(
    labels: List[int], subsets: List[List[int]]
) -> float:
    """Compute information gain from splitting labels into subsets."""
    n = len(labels)
    base_entropy = entropy(labels)
    weighted_entropy = sum((len(s) / n) * entropy(s) for s in subsets)
    return base_entropy - weighted_entropy


def gini_impurity(labels: List[int]) -> float:
    """Compute Gini impurity of a list of labels."""
    n = len(labels)
    if n == 0:
        return 0.0
    counts = Counter(labels)
    return 1 - sum((count / n) ** 2 for count in counts.values())


# ---------------------------------------------------------------------------
# Decision Tree Node
# ---------------------------------------------------------------------------
class TreeNode:
    def __init__(self, predicted_class: int = None, feature_index: int = None, value=None, true_branch=None, false_branch=None):
        self.predicted_class = predicted_class
        self.feature_index = feature_index
        self.value = value
        self.true_branch = true_branch
        self.false_branch = false_branch


# ---------------------------------------------------------------------------
# Build a simple decision tree for discrete/binary features
# ---------------------------------------------------------------------------
def build_tree(
    X: List[List[Any]], y: List[int], feature_names: List[str], depth: int = 0, max_depth: int = 3
) -> TreeNode:
    """
    Build a classification tree using information gain.
    Features are assumed discrete/categorical (equality test).
    """
    # If all labels are the same, return a leaf
    if len(set(y)) == 1:
        return TreeNode(predicted_class=y[0])

    # If no features left or max depth reached, return majority class leaf
    if not X or depth >= max_depth:
        return TreeNode(predicted_class=Counter(y).most_common(1)[0][0])

    n_features = len(X[0])
    n_samples = len(y)
    best_gain = -1
    best_feature = None
    best_value = None
    best_subsets = None

    for feature_index in range(n_features):
        # Try each unique value as a split point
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
                best_subsets = (true_y, false_y)

    # If no useful split found, return leaf
    if best_gain <= 0 or best_feature is None:
        return TreeNode(predicted_class=Counter(y).most_common(1)[0][0])

    # Split data
    true_X = [xi for xi in X if xi[best_feature] == best_value]
    true_y = [yi for xi, yi in zip(X, y) if xi[best_feature] == best_value]
    false_X = [xi for xi in X if xi[best_feature] != best_value]
    false_y = [yi for xi, yi in zip(X, y) if xi[best_feature] != best_value]

    true_branch = build_tree(true_X, true_y, feature_names, depth + 1, max_depth)
    false_branch = build_tree(false_X, false_y, feature_names, depth + 1, max_depth)

    return TreeNode(
        feature_index=best_feature,
        value=best_value,
        true_branch=true_branch,
        false_branch=false_branch,
    )


def predict_tree(node: TreeNode, x: List[Any]) -> int:
    """Predict class label for one sample."""
    if node.predicted_class is not None:
        return node.predicted_class
    if x[node.feature_index] == node.value:
        return predict_tree(node.true_branch, x)
    return predict_tree(node.false_branch, x)


def print_tree(node: TreeNode, feature_names: List[str], indent: str = ""):
    """Recursively print tree structure."""
    if node.predicted_class is not None:
        print(f"{indent}Predict class: {node.predicted_class}")
        return
    print(f"{indent}Is {feature_names[node.feature_index]} == {node.value}?")
    print(f"{indent}  True:")
    print_tree(node.true_branch, feature_names, indent + "    ")
    print(f"{indent}  False:")
    print_tree(node.false_branch, feature_names, indent + "    ")


# ---------------------------------------------------------------------------
# Demo: Play tennis based on weather
# ---------------------------------------------------------------------------
def demo_weather_tree():
    """
    Classic toy dataset: predict whether to play tennis.
    Features: Outlook, Temperature, Humidity, Wind
    """
    feature_names = ["Outlook", "Temp", "Humidity", "Wind"]
    X = [
        ["Sunny", "Hot", "High", "Weak"],
        ["Sunny", "Hot", "High", "Strong"],
        ["Overcast", "Hot", "High", "Weak"],
        ["Rain", "Mild", "High", "Weak"],
        ["Rain", "Cool", "Normal", "Weak"],
        ["Rain", "Cool", "Normal", "Strong"],
        ["Overcast", "Cool", "Normal", "Strong"],
        ["Sunny", "Mild", "High", "Weak"],
        ["Sunny", "Cool", "Normal", "Weak"],
        ["Rain", "Mild", "Normal", "Weak"],
        ["Sunny", "Mild", "Normal", "Strong"],
        ["Overcast", "Mild", "High", "Strong"],
        ["Overcast", "Hot", "Normal", "Weak"],
        ["Rain", "Mild", "High", "Strong"],
    ]
    y = [0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0]  # 1 = Play, 0 = Don't play

    tree = build_tree(X, y, feature_names, max_depth=3)

    print("Decision Tree Demo: Play Tennis?")
    print("=" * 40)
    print_tree(tree, feature_names)

    # Test on training data
    predictions = [predict_tree(tree, x) for x in X]
    accuracy = sum(p == t for p, t in zip(predictions, y)) / len(y)
    print(f"\nTraining accuracy: {accuracy:.2%}")


# ---------------------------------------------------------------------------
# Demo: Entropy and Gini impurity
# ---------------------------------------------------------------------------
def demo_impurity():
    """Show entropy and Gini impurity for different label distributions."""
    distributions = [
        ([0, 0, 0, 0, 0], "Pure (all 0)"),
        ([1, 1, 1, 1, 1], "Pure (all 1)"),
        ([0, 0, 0, 1, 1], "Mixed 60/40"),
        ([0, 1, 0, 1, 0, 1], "50/50"),
    ]

    print("\nImpurity Measures")
    print(f"{'Distribution':<20} | {'Entropy':<10} | {'Gini':<10}")
    print("-" * 45)
    for labels, desc in distributions:
        print(f"{desc:<20} | {entropy(labels):<10.4f} | {gini_impurity(labels):<10.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    demo_impurity()
    demo_weather_tree()
