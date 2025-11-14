from decision_tree import DecisionTreeClassifier


def _build_simple_dataset():
    X = [
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
        [1, 0],
        [0, 1],
    ]
    y = [0, 0, 1, 1, 1, 0]
    return X, y


def main() -> None:
    X, y = _build_simple_dataset()

    clf = DecisionTreeClassifier(max_depth=3, min_samples_split=2)
    clf.fit(X, y)

    accuracy = clf.score(X, y)
    print(f"Accuracy on training data: {accuracy:.2f}")

    new_samples = [[0, 0], [1, 1], [1, 0]]
    predictions = clf.predict(new_samples)
    print(f"Predictions for {new_samples}: {predictions}")


if __name__ == "__main__":
    main()
