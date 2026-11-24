"""Summarize six-class predictions and the derived normal/defect decision."""

from ...data.prepared_dataset import CLASSIFICATION_CLASSES


def summarize(confusion: list[list[int]], loss: float) -> dict:
    def ratio(numerator: int, denominator: int) -> float | None:
        return numerator / denominator if denominator else None

    support = [sum(row) for row in confusion]
    predicted = [sum(column) for column in zip(*confusion)]
    per_class = {}
    for index, name in enumerate(CLASSIFICATION_CLASSES):
        correct = confusion[index][index]
        actual, guesses = support[index], predicted[index]
        per_class[name] = {
            "support": actual, "predicted": guesses,
            "precision": ratio(correct, guesses), "recall": ratio(correct, actual),
            "f1": ratio(2 * correct, actual + guesses) if actual else None,
        }
    f1 = [entry["f1"] for entry in per_class.values() if entry["support"]]
    defect_count = sum(support[1:])
    false_negative = sum(row[0] for row in confusion[1:])
    return {
        "loss": loss, "accuracy": ratio(sum(confusion[i][i] for i in range(len(support))), sum(support)),
        "macro_f1": sum(f1) / len(f1) if f1 else None, "macro_f1_classes": len(f1),
        "per_class": per_class, "confusion_matrix": confusion,
        "known_defect_recall": ratio(defect_count - false_negative, defect_count),
        "false_negative_rate": ratio(false_negative, defect_count),
        "false_positive_rate": ratio(sum(confusion[0][1:]), support[0]),
    }
