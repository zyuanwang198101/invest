from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Sequence, Tuple


@dataclass
class _TreeNode:
    """Internal representation of a decision tree node."""

    feature_index: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["_TreeNode"] = None
    right: Optional["_TreeNode"] = None
    prediction: Optional[Any] = None

    @property
    def is_leaf(self) -> bool:
        return self.prediction is not None


class DecisionTreeClassifier:
    """
    A simple, CART-inspired decision tree classifier implemented from scratch.

    The implementation supports numeric features and uses the Gini impurity to
    determine the best splits. It includes a handful of tunable hyperparameters
    that mirror a subset of the scikit-learn API for familiarity.
    """

    def __init__(
        self,
        *,
        max_depth: Optional[int] = None,
        min_samples_split: int = 2,
        min_impurity_decrease: float = 0.0,
    ) -> None:
        if max_depth is not None and max_depth <= 0:
            raise ValueError("max_depth must be a positive integer or None.")
        if min_samples_split < 2:
            raise ValueError("min_samples_split must be at least 2.")
        if min_impurity_decrease < 0:
            raise ValueError("min_impurity_decrease must be non-negative.")

        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_impurity_decrease = min_impurity_decrease

        self.n_features_: Optional[int] = None
        self.classes_: Optional[List[Any]] = None
        self._root: Optional[_TreeNode] = None

    # --------------------------------------------------------------------- #
    # Public API
    # --------------------------------------------------------------------- #
    def fit(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> "DecisionTreeClassifier":
        """
        Fit the decision tree classifier on the provided training data.

        Parameters
        ----------
        X : Sequence[Sequence[float]]
            2D collection of numeric feature vectors.
        y : Sequence[Any]
            1D collection of labels.
        """
        X_list, y_list = self._validate_input(X, y)
        self.n_features_ = len(X_list[0]) if X_list else 0
        self.classes_ = sorted({label for label in y_list})

        self._root = self._build_tree(X_list, y_list, depth=0)
        return self

    def predict(self, X: Sequence[Sequence[float]]) -> List[Any]:
        """
        Predict labels for a collection of input samples.

        Parameters
        ----------
        X : Sequence[Sequence[float]]
            2D collection of numeric feature vectors.
        """
        if self._root is None:
            raise RuntimeError("The classifier has not been fitted yet.")

        samples = self._ensure_2d_input(X, expect_features=self.n_features_)
        return [self._predict_single(sample, self._root) for sample in samples]

    def score(self, X: Sequence[Sequence[float]], y: Sequence[Any]) -> float:
        """Compute the classification accuracy on labeled data."""
        predictions = self.predict(X)
        if len(predictions) != len(y):
            raise ValueError("X and y must contain the same number of samples.")
        correct = sum(int(pred == truth) for pred, truth in zip(predictions, y))
        return correct / len(y) if y else 0.0

    # --------------------------------------------------------------------- #
    # Internal helpers
    # --------------------------------------------------------------------- #
    def _build_tree(
        self,
        X: List[List[float]],
        y: List[Any],
        depth: int,
    ) -> _TreeNode:
        node = _TreeNode()
        num_samples = len(y)
        num_labels = len(set(y))

        if (
            num_labels == 1
            or num_samples < self.min_samples_split
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            node.prediction = self._majority_label(y)
            return node

        best_feat, best_threshold, best_gain = self._best_split(X, y)
        if best_feat is None or best_gain < self.min_impurity_decrease:
            node.prediction = self._majority_label(y)
            return node

        left_indices = [i for i, sample in enumerate(X) if sample[best_feat] <= best_threshold]
        right_indices = [i for i, sample in enumerate(X) if sample[best_feat] > best_threshold]

        left_X = [X[i] for i in left_indices]
        left_y = [y[i] for i in left_indices]
        right_X = [X[i] for i in right_indices]
        right_y = [y[i] for i in right_indices]

        node.feature_index = best_feat
        node.threshold = best_threshold
        node.left = self._build_tree(left_X, left_y, depth + 1)
        node.right = self._build_tree(right_X, right_y, depth + 1)
        return node

    def _best_split(self, X: List[List[float]], y: List[Any]) -> Tuple[Optional[int], Optional[float], float]:
        best_gain = 0.0
        best_feature = None
        best_threshold = None
        current_impurity = self._gini(y)
        n_samples = len(y)

        n_features = len(X[0])
        for feature_idx in range(n_features):
            values = sorted({sample[feature_idx] for sample in X})
            if len(values) == 1:
                continue

            thresholds = [(values[i] + values[i + 1]) / 2.0 for i in range(len(values) - 1)]
            for threshold in thresholds:
                left_y = [label for sample, label in zip(X, y) if sample[feature_idx] <= threshold]
                right_y = [label for sample, label in zip(X, y) if sample[feature_idx] > threshold]
                if not left_y or not right_y:
                    continue

                impurity_left = self._gini(left_y)
                impurity_right = self._gini(right_y)
                weighted_impurity = (
                    len(left_y) / n_samples * impurity_left
                    + len(right_y) / n_samples * impurity_right
                )

                gain = current_impurity - weighted_impurity
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold

        return best_feature, best_threshold, best_gain

    @staticmethod
    def _gini(labels: Iterable[Any]) -> float:
        counts = {}
        total = 0
        for label in labels:
            counts[label] = counts.get(label, 0) + 1
            total += 1
        impurity = 1.0
        for count in counts.values():
            probability = count / total
            impurity -= probability ** 2
        return impurity

    def _majority_label(self, labels: Sequence[Any]) -> Any:
        counts = {}
        for label in labels:
            counts[label] = counts.get(label, 0) + 1

        # Deterministic tie-breaking by class order discovered during fitting.
        assert self.classes_ is not None
        return max(self.classes_, key=lambda label: (counts.get(label, 0), -self.classes_.index(label)))

    def _predict_single(self, sample: Sequence[float], node: _TreeNode) -> Any:
        if node.is_leaf:
            return node.prediction
        assert node.feature_index is not None and node.threshold is not None
        if sample[node.feature_index] <= node.threshold:
            assert node.left is not None
            return self._predict_single(sample, node.left)
        assert node.right is not None
        return self._predict_single(sample, node.right)

    # ------------------------------------------------------------------ #
    # Input validation utilities
    # ------------------------------------------------------------------ #
    def _validate_input(
        self,
        X: Sequence[Sequence[float]],
        y: Sequence[Any],
    ) -> Tuple[List[List[float]], List[Any]]:
        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of samples.")
        if len(X) == 0:
            raise ValueError("Training data is empty.")

        samples = self._ensure_2d_input(X)
        converted_X: List[List[float]] = []
        for sample in samples:
            converted_sample: List[float] = []
            for value in sample:
                try:
                    converted_sample.append(float(value))
                except (TypeError, ValueError) as exc:
                    raise TypeError(
                        "All feature values must be numeric (int or float)."
                    ) from exc
            converted_X.append(converted_sample)

        return converted_X, list(y)

    def _ensure_2d_input(
        self,
        X: Sequence[Sequence[float]],
        *,
        expect_features: Optional[int] = None,
    ) -> List[List[float]]:
        if not isinstance(X, Sequence):
            raise TypeError("Expected X to be a sequence of samples.")
        samples: List[List[float]] = []
        for sample in X:
            if not isinstance(sample, Sequence):
                raise TypeError("Each sample must be a sequence of feature values.")
            sample_list = list(sample)
            if expect_features is not None and len(sample_list) != expect_features:
                raise ValueError(
                    f"Expected samples with {expect_features} features, "
                    f"but found {len(sample_list)}."
                )
            samples.append(sample_list)
        if not samples:
            raise ValueError("Input data is empty.")
        return samples


__all__ = ["DecisionTreeClassifier"]
