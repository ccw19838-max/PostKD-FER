import csv
import json
import math

import pytest

from scripts.training.balanced_selection import (
    head_retention_eligible,
    head_retention_selection_score,
    selection_reference_from_history,
)


def _metrics(matrix):
    total = sum(map(sum, matrix))
    recalls = [
        100.0 * matrix[c][c] / sum(matrix[c]) if sum(matrix[c]) else 0.0
        for c in range(7)
    ]
    return {
        'accuracy': 100.0 * sum(matrix[c][c] for c in range(7)) / total if total else 0.0,
        'mean_class_acc': sum(recalls) / 7,
        'macro_f1': 80.0,
        'confusion_matrix': matrix,
    }


def _reference():
    matrix = [[0] * 7 for _ in range(7)]
    for c in (0, 3, 4, 5, 6):
        matrix[c][c] = 90
        matrix[c][3 if c != 3 else 6] = 10
    for c in (1, 2):
        matrix[c][c] = 60
        matrix[c][6] = 40
    return matrix


def _copy(matrix):
    return [row[:] for row in matrix]


def test_tail_recall_gain_with_preserved_heads_is_eligible():
    reference = _reference()
    candidate = _copy(reference)
    for c in (1, 2):
        candidate[c][c] += 10
        candidate[c][6] -= 10
    eligible, details = head_retention_eligible(_metrics(candidate), _metrics(reference))
    assert eligible
    assert details['deltas']['tail_mean_recall'] == pytest.approx(10.0)
    assert details['deltas']['head_mean_recall'] == 0.0


def test_tail_recall_gain_cannot_hide_strong_class_collapse():
    reference = _reference()
    candidate = _copy(reference)
    for c in (1, 2):
        candidate[c][c] += 20
        candidate[c][6] -= 20
    candidate[3][3] -= 30
    candidate[3][6] += 30
    current, baseline = _metrics(candidate), _metrics(reference)
    assert current['accuracy'] > baseline['accuracy']
    assert current['mean_class_acc'] > baseline['mean_class_acc']
    eligible, details = head_retention_eligible(current, baseline)
    assert not eligible
    assert 'class_recall_drop:happiness' in details['reasons']
    assert head_retention_selection_score(current, baseline) == -math.inf


def test_tail_precision_guard_rejects_false_positive_rebalancing():
    reference = _reference()
    candidate = _copy(reference)
    for c in (0, 3, 4, 5, 6):
        error_column = 3 if c != 3 else 6
        candidate[c][error_column] -= 10
        candidate[c][1] += 5
        candidate[c][2] += 5
    for c in (1, 2):
        candidate[c][c] += 1
        candidate[c][6] -= 1
    eligible, details = head_retention_eligible(_metrics(candidate), _metrics(reference))
    assert not eligible
    assert details['deltas']['tail_mean_recall'] > 0
    assert details['deltas']['head_mean_recall'] == 0
    assert 'tail_precision_drop' in details['reasons']
    assert details['deltas']['head_to_tail_false_positive_rate'] > 0
    assert 'head_to_tail_false_positive_rate_increase' not in details['reasons']


def test_zero_support_and_zero_predictions_are_finite():
    matrix = [[0] * 7 for _ in range(7)]
    matrix[3][3] = 10
    eligible, details = head_retention_eligible(_metrics(matrix), _metrics(matrix))
    assert eligible
    assert all(math.isfinite(v) for v in details['candidate']['precision'])
    assert details['candidate']['precision'][1] == 0


def test_reference_requires_matching_class_supports():
    baseline = _reference()
    candidate = _copy(baseline)
    candidate[1][1] += 1
    with pytest.raises(ValueError, match='matched class supports'):
        head_retention_eligible(_metrics(candidate), _metrics(baseline))


def test_csv_reference_uses_only_eligible_validation_rows(tmp_path):
    path = tmp_path / 'epoch_metrics.csv'
    fields = [
        'epoch', 'val_accuracy', 'val_mean_class_accuracy', 'val_macro_f1',
        'confusion_matrix', 'train_accuracy', 'official_test_accuracy',
    ]
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for epoch, accuracy, mca, f1, train, test in (
                (1, 84.0, 95.0, 99.0, 100, 100),
                (2, 89.0, 81.0, 80.0, 10, 10),
                (3, 89.1, 81.0, 83.0, 0, 0)):
            writer.writerow(dict(
                epoch=epoch, val_accuracy=accuracy,
                val_mean_class_accuracy=mca, val_macro_f1=f1,
                confusion_matrix=json.dumps(_reference()),
                train_accuracy=train, official_test_accuracy=test,
            ))
    reference = selection_reference_from_history(path)
    assert reference['epoch'] == 3
    assert reference['selection_score'] == pytest.approx(81.083)
    assert 'official_test_accuracy' not in reference
    assert 'train_accuracy' not in reference


def test_csv_without_validation_columns_is_rejected(tmp_path):
    path = tmp_path / 'test_metrics.csv'
    path.write_text('epoch,accuracy,mean_class_acc\n1,99,99\n')
    with pytest.raises(ValueError, match='validation columns'):
        selection_reference_from_history(path)


def test_csv_without_accuracy_eligible_reference_is_rejected(tmp_path):
    path = tmp_path / 'epoch_metrics.csv'
    path.write_text(
        'epoch,val_accuracy,val_mean_class_accuracy,val_macro_f1,confusion_matrix\n'
        '1,10,14,3,[]\n'
    )
    with pytest.raises(ValueError, match='no accuracy-eligible'):
        selection_reference_from_history(path)
