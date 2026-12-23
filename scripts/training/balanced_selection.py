"""Optional validation-only retention guards for long-tail experiments.

Thresholds are in percentage points. Passing these practical screening guards
does not establish statistical significance. The trainer's default selection
rule is unchanged unless its caller explicitly opts into these helpers.
"""

import csv
import json
import math
from pathlib import Path


CLASS_NAMES = (
    'surprise', 'fear', 'disgust', 'happiness', 'sadness', 'anger', 'neutral',
)
TAIL_CLASSES = (1, 2)
HEAD_CLASSES = (0, 3, 4, 5, 6)
STRONG_CLASSES = (3, 6)


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{name} must be finite')
    return value


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _confusion_metrics(metrics):
    """Rows are true labels and columns predictions, in the RAF class order."""
    matrix = metrics.get('confusion_matrix')
    if isinstance(matrix, str):
        matrix = json.loads(matrix)
    if matrix is None or len(matrix) != 7:
        raise ValueError('a seven-class confusion_matrix is required')
    matrix = [list(row) for row in matrix]
    if any(len(row) != 7 for row in matrix):
        raise ValueError('confusion_matrix must have shape (7, 7)')
    matrix = [[_finite(v, 'confusion count') for v in row] for row in matrix]
    if any(v < 0 for row in matrix for v in row):
        raise ValueError('confusion counts must be non-negative')
    support = [sum(row) for row in matrix]
    predicted = [sum(row[c] for row in matrix) for c in range(7)]
    recall = [
        100.0 * matrix[c][c] / support[c] if support[c] else 0.0
        for c in range(7)
    ]
    precision = [
        100.0 * matrix[c][c] / predicted[c] if predicted[c] else 0.0
        for c in range(7)
    ]
    head_support = sum(support[c] for c in HEAD_CLASSES)
    head_tail_errors = sum(
        matrix[row][column]
        for row in HEAD_CLASSES for column in TAIL_CLASSES
    )
    return {
        'support': support,
        'recall': recall,
        'precision': precision,
        'head_to_tail_false_positive_rate': (
            100.0 * head_tail_errors / head_support if head_support else 0.0
        ),
    }


def selection_reference_from_history(path, accuracy_floor=85.7):
    """Choose a fixed reference from an internal-validation epoch CSV.

    Read validation columns only. Among accuracy-eligible rows, maximize
    MCA + 0.001 * macro-F1, preserving the earliest row on a tie. A run with
    no eligible row cannot provide a retention reference. This helper neither
    locates nor loads official test/validation prediction files.
    """
    path = Path(path)
    if path.suffix.lower() != '.csv':
        raise ValueError('reference history must be an epoch validation CSV')
    accuracy_floor = _finite(accuracy_floor, 'accuracy_floor')
    if not 0.0 <= accuracy_floor <= 100.0:
        raise ValueError('accuracy_floor must be in [0, 100]')
    required = {
        'epoch', 'val_accuracy', 'val_mean_class_accuracy', 'val_macro_f1',
        'confusion_matrix',
    }
    best = None
    with path.open(newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError('history is missing required validation columns')
        for row in reader:
            accuracy = _finite(row['val_accuracy'], 'val_accuracy')
            if accuracy < accuracy_floor:
                continue
            metrics = {
                'epoch': int(row['epoch']),
                'accuracy': accuracy,
                'mean_class_acc': _finite(
                    row['val_mean_class_accuracy'], 'val_mean_class_accuracy'
                ),
                'macro_f1': _finite(row['val_macro_f1'], 'val_macro_f1'),
                'confusion_matrix': json.loads(row['confusion_matrix']),
            }
            metrics['class_acc'] = _confusion_metrics(metrics)['recall']
            metrics['selection_score'] = (
                metrics['mean_class_acc'] + 0.001 * metrics['macro_f1']
            )
            if best is None or metrics['selection_score'] > best['selection_score']:
                best = metrics
    if best is None:
        raise ValueError('history has no accuracy-eligible validation checkpoint')
    best.update(source=str(path.resolve()), accuracy_floor=accuracy_floor)
    return best


def head_retention_eligible(metrics, reference, accuracy_drop=0.3,
                            head_mean_drop=1.0, class_drop=3.0,
                            strong_class_drop=2.0, tail_precision_drop=2.0):
    """Return ``(eligible, details)`` for matched validation predictions.

    Head recall uses the unweighted mean of classes 0/3/4/5/6. Happiness and
    Neutral have the tighter per-class limit. Tail precision is the mean of
    Fear/Disgust. Head-to-tail false-positive rate is sample weighted and is
    diagnostic only, not an additional eligibility constraint.

    Matrices must have matching class supports. Zero-support classes are
    omitted from recall and tail-precision guards; zero predictions yield
    zero precision. Thus absent classes are safe without rewarding an
    abandoned tail class that remains present in the validation data.
    """
    thresholds = {
        'accuracy_drop': accuracy_drop,
        'head_mean_drop': head_mean_drop,
        'class_drop': class_drop,
        'strong_class_drop': strong_class_drop,
        'tail_precision_drop': tail_precision_drop,
    }
    thresholds = {key: _finite(v, key) for key, v in thresholds.items()}
    if any(v < 0 for v in thresholds.values()):
        raise ValueError('retention thresholds must be non-negative')
    current = _confusion_metrics(metrics)
    baseline = _confusion_metrics(reference)
    if current['support'] != baseline['support']:
        raise ValueError('candidate and reference require matched class supports')
    supported_head = [c for c in HEAD_CLASSES if baseline['support'][c] > 0]
    supported_tail = [c for c in TAIL_CLASSES if baseline['support'][c] > 0]
    class_deltas = [current['recall'][c] - baseline['recall'][c] for c in range(7)]
    accuracy_delta = (
        _finite(metrics['accuracy'], 'candidate accuracy')
        - _finite(reference['accuracy'], 'reference accuracy')
    )
    head_mean_delta = _mean([class_deltas[c] for c in supported_head])
    tail_precision_delta = _mean([
        current['precision'][c] - baseline['precision'][c]
        for c in supported_tail
    ])
    head_fp_delta = (
        current['head_to_tail_false_positive_rate']
        - baseline['head_to_tail_false_positive_rate']
    )
    reasons = []
    tolerance = 1e-9
    if accuracy_delta < -thresholds['accuracy_drop'] - tolerance:
        reasons.append('accuracy_drop')
    if head_mean_delta < -thresholds['head_mean_drop'] - tolerance:
        reasons.append('head_mean_drop')
    for c in supported_head:
        limit = (thresholds['strong_class_drop'] if c in STRONG_CLASSES
                 else thresholds['class_drop'])
        if class_deltas[c] < -limit - tolerance:
            reasons.append(f'class_recall_drop:{CLASS_NAMES[c]}')
    if tail_precision_delta < -thresholds['tail_precision_drop'] - tolerance:
        reasons.append('tail_precision_drop')
    return not reasons, {
        'eligible': not reasons,
        'reasons': reasons,
        'thresholds': thresholds,
        'deltas': {
            'accuracy': accuracy_delta,
            'head_mean_recall': head_mean_delta,
            'class_recall': dict(zip(CLASS_NAMES, class_deltas)),
            'tail_mean_precision': tail_precision_delta,
            'tail_mean_recall': _mean([class_deltas[c] for c in supported_tail]),
            'head_to_tail_false_positive_rate': head_fp_delta,
        },
        'candidate': current,
        'reference': baseline,
    }


def head_retention_selection_score(metrics, reference, **thresholds):
    """Optional guarded MCA score; rejected candidates have score ``-inf``."""
    eligible, _details = head_retention_eligible(metrics, reference, **thresholds)
    if not eligible:
        return -math.inf
    return (
        _finite(metrics['mean_class_acc'], 'mean_class_acc')
        + 0.001 * _finite(metrics['macro_f1'], 'macro_f1')
    )
