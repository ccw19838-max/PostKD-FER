"""Audit and summarize completed RAF-DB experiments without running a model.

All accuracy, MCA, F1 and recall values are percentages. Standard deviation is
the sample standard deviation (ddof=1); one seed has std=null, never zero.
The official 3,068-image test predictions are required for a verified result.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

CLASS_NAMES = ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral']
METRICS = ('accuracy', 'mean_class_acc', 'macro_f1')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def metrics_from_confusion(matrix):
    if len(matrix) != 7 or any(len(row) != 7 for row in matrix):
        raise ValueError('expected a 7 by 7 confusion matrix')
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 0 for row in matrix for value in row):
        raise ValueError('confusion matrix counts must be nonnegative integers')
    support = [sum(row) for row in matrix]
    predicted = [sum(row[column] for row in matrix) for column in range(7)]
    count = sum(support)
    if not count:
        raise ValueError('empty confusion matrix')
    recall = [100.0 * matrix[i][i] / support[i] if support[i] else 0.0 for i in range(7)]
    f1 = [200.0 * matrix[i][i] / (support[i] + predicted[i]) if support[i] + predicted[i] else 0.0 for i in range(7)]
    return {'accuracy': 100.0 * sum(matrix[i][i] for i in range(7)) / count,
            'mean_class_acc': statistics.mean(recall), 'macro_f1': statistics.mean(f1),
            'class_acc': recall, 'class_f1': f1, 'support': support,
            'samples': count, 'confusion_matrix': matrix}


def read_predictions(path):
    matrix = [[0] * 7 for _ in range(7)]
    labels = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not {'sample_id', 'true_label', 'predicted_label'}.issubset(reader.fieldnames or []):
            raise ValueError('prediction CSV must contain sample_id, true_label, predicted_label')
        for line_number, row in enumerate(reader, 2):
            name = row['sample_id']
            target, prediction = int(row['true_label']), int(row['predicted_label'])
            if not name or name in labels:
                raise ValueError(f'empty or duplicate sample_id at CSV line {line_number}')
            if not name.startswith('test_'):
                raise ValueError(f'non-official-test sample name at CSV line {line_number}: {name}')
            if not 0 <= target < 7 or not 0 <= prediction < 7:
                raise ValueError(f'class outside 0..6 at CSV line {line_number}')
            labels[name] = target
            matrix[target][prediction] += 1
    return metrics_from_confusion(matrix), labels


def descriptive(values):
    values = list(values)
    if not values:
        return {'n': 0, 'mean': None, 'std': None, 'std_ddof': 1}
    return {'n': len(values), 'mean': statistics.mean(values),
            'std': statistics.stdev(values) if len(values) > 1 else None, 'std_ddof': 1}


def find_plan(root):
    for name in ('suite_manifest.json', 'experiment_manifest.json', 'experiment_plan.json', 'plan.json'):
        path = root / name
        if path.is_file():
            return read_json(path), path
    return None, None


def planned_runs(root, plan):
    entries = plan.get('runs', []) if plan else []
    if entries:
        result = []
        for entry in entries:
            raw_path = entry.get('relative_dir', entry.get('run_dir', entry.get('directory', entry.get('name'))))
            if raw_path is None:
                raise ValueError('plan run needs run_dir or directory')
            path = Path(raw_path)
            if not path.is_absolute():
                path = root / path
            # A portable manifest cannot make this collector read unrelated runs.
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f'planned run lies outside experiment root: {raw_path}')
            result.append((entry, path))
        return result
    return [({}, path.parent) for path in sorted(root.rglob('run_config.json'))
            if 'summary' not in path.relative_to(root).parts]


def inspect_run(entry, run_dir, expected_samples=3068, formal=True):
    record = {'run_dir': str(run_dir), 'variant': entry.get('variant', entry.get('recipe', entry.get('method', run_dir.name))),
              'seed': entry.get('seed'), 'status': 'incomplete', 'issues': [], 'metrics': None}
    labels = None
    try:
        config = read_json(run_dir / 'run_config.json')
        record['seed'] = int(config.get('seed', record['seed']))
        if entry.get('seed') is not None and int(entry['seed']) != record['seed']:
            raise ValueError('seed differs from the experiment plan')
        record['model_size'] = config.get('model_size')
        record['use_msc'] = bool(config.get('use_msc', False))
        split_sha = hashlib.sha256((run_dir / 'data_split.json').read_bytes()).hexdigest()
        if config.get('data_split_sha256') != split_sha:
            raise ValueError('recorded train/validation split SHA is missing or inconsistent')
        record['data_split_sha256'] = split_sha
        training_status = read_json(run_dir / 'training_status.json')
        record['training_status'] = training_status.get('status')
        if record['training_status'] not in ('completed', 'early_stopped'):
            raise ValueError('training is not complete or validation-early-stopped')
        requested_epochs = training_status.get('requested_epochs')
        completed_epochs = training_status.get('completed_epochs')
        if (not isinstance(requested_epochs, int) or isinstance(requested_epochs, bool)
                or not isinstance(completed_epochs, int) or isinstance(completed_epochs, bool)
                or not 1 <= completed_epochs <= requested_epochs
                or requested_epochs != config.get('epochs')):
            raise ValueError('requested/completed training epoch counts are absent or inconsistent with run_config')
        if ((record['training_status'] == 'completed' and completed_epochs != requested_epochs)
                or (formal and (record['training_status'] != 'completed' or completed_epochs != requested_epochs))):
            raise ValueError('formal fixed-budget experiments require completed status and every requested epoch')
        if entry.get('plan_sha256'):
            run_manifest = read_json(run_dir / 'run_manifest.json')
            if run_manifest.get('plan_sha256') != entry['plan_sha256']:
                raise ValueError('run manifest plan SHA differs from the suite entry')
            for filename in ('run_config.json', 'training_status.json'):
                actual_sha = hashlib.sha256((run_dir / filename).read_bytes()).hexdigest()
                if run_manifest.get('artifacts', {}).get(filename) != actual_sha:
                    raise ValueError(f'{filename} SHA differs from the committed run manifest')
        best = read_json(run_dir / 'best_metrics.json')
        record['selected_epoch'] = best.get('epoch')
        record['selection_metric'] = best.get('selection_metric', config.get('selection_metric'))
        record['validation'] = best.get('validation', best.get('metrics'))
        official = read_json(run_dir / 'official_test_metrics.json')
        declared = official.get('metrics', official.get('official_test'))
        if not isinstance(declared, dict):
            raise ValueError('official test metrics object is absent')
        if official.get('samples') != expected_samples:
            raise ValueError(f'expected {expected_samples} official test samples')
        if official.get('class_names') != CLASS_NAMES:
            raise ValueError('official evaluation class names/order are absent or incompatible')
        if official.get('selected_epoch') != record['selected_epoch']:
            raise ValueError('official evaluation epoch differs from validation selection')
        if official.get('checkpoint_sha256') != training_status.get('best_checkpoint_sha256'):
            raise ValueError('official checkpoint SHA differs from the completed training selection')
        if not official.get('checkpoint_sha256') or not official.get('label_file_sha256'):
            raise ValueError('official evaluation source hashes are missing')
        if config.get('label_file_sha256') != official['label_file_sha256']:
            raise ValueError('training and test label-file SHA values differ')
        if official.get('tta', False) or official.get('calibration'):
            raise ValueError('base experiment summary expects uncalibrated, single-view test evaluation')
        prediction_path = run_dir / 'official_test_predictions.csv'
        if not prediction_path.is_file() and official.get('predictions_output'):
            # Honor the file name, not an old machine absolute path.
            prediction_path = run_dir / Path(official['predictions_output'].replace('\\', '/')).name
        metrics, labels = read_predictions(prediction_path)
        if metrics['samples'] != expected_samples or min(metrics['support']) <= 0:
            raise ValueError('prediction count/class coverage differs from the complete official test')
        for key in METRICS:
            value = float(declared[key])
            if not math.isfinite(value) or not math.isclose(value, metrics[key], abs_tol=1e-5):
                raise ValueError(f'{key} differs between official JSON and per-image predictions')
        if declared.get('confusion_matrix') != metrics['confusion_matrix']:
            raise ValueError('confusion matrix differs between official JSON and per-image predictions')
        history = read_json(run_dir / 'training_history.json')
        if not history.get('train_loss') or len(history['train_loss']) != len(history.get('val_loss', [])):
            raise ValueError('training history is absent or inconsistent')
        record['epochs_recorded'] = len(history['train_loss'])
        if record['epochs_recorded'] != completed_epochs:
            raise ValueError('training history length differs from completed epoch count')
        if not record['selected_epoch'] or not 1 <= int(record['selected_epoch']) <= record['epochs_recorded']:
            raise ValueError('selected epoch is outside the recorded training history')
        record['metrics'] = metrics
        record['checkpoint_sha256'] = official.get('checkpoint_sha256')
        record['label_file_sha256'] = official.get('label_file_sha256')
        record['parameters'] = official.get('total_parameters')
        record['status'] = 'verified'
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        record['issues'].append(str(error))
    return record, labels


def plot_run(record, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics = record['metrics']
    matrix = metrics['confusion_matrix']
    figure, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for ax, normalized in zip(axes, (False, True)):
        values = [[100.0 * n / metrics['support'][i] for n in row] for i, row in enumerate(matrix)] if normalized else matrix
        drawing = ax.imshow(values, cmap='Blues', vmin=0, vmax=100 if normalized else None)
        for i in range(7):
            for j in range(7):
                text = f'{values[i][j]:.1f}' if normalized else str(values[i][j])
                ax.text(j, i, text, ha='center', va='center', fontsize=7,
                        color='white' if values[i][j] > drawing.norm.vmax * 0.55 else 'black')
        ax.set_xticks(range(7), CLASS_NAMES, rotation=45, ha='right')
        ax.set_yticks(range(7), CLASS_NAMES)
        ax.set(xlabel='Predicted class', ylabel='True class', title='Row recall (%)' if normalized else 'Counts')
        figure.colorbar(drawing, ax=ax, shrink=0.75)
    figure.suptitle(f"{record['variant']} / seed {record['seed']} / official RAF-DB test")
    figure.savefig(output / 'confusion_matrix.png', dpi=180)
    plt.close(figure)
    history = read_json(Path(record['run_dir']) / 'training_history.json')
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for key, label in (('train_loss', 'Train'), ('val_loss', 'Validation')):
        values = history.get(key, [])
        axes[0].plot(range(1, len(values) + 1), values, label=label)
    for key, label in (('train_acc', 'Train accuracy'), ('val_acc', 'Validation accuracy'),
                       ('val_mean_acc', 'Validation MCA'), ('val_macro_f1', 'Validation macro F1')):
        values = history.get(key, [])
        if values:
            axes[1].plot(range(1, len(values) + 1), values, label=label)
    for ax in axes:
        ax.axvline(record['selected_epoch'], color='black', linestyle=':', label='Selected epoch')
        ax.set_xlabel('Epoch')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel('Loss')
    axes[1].set_ylabel('Percent')
    figure.savefig(output / 'training_curves.png', dpi=180)
    plt.close(figure)


def collect_results(experiment_root, output_dir=None, plots=True, expected_samples=3068):
    root = Path(experiment_root).resolve()
    output = Path(output_dir).resolve() if output_dir else root / 'summary'
    output.mkdir(parents=True, exist_ok=True)
    plan, plan_path = find_plan(root)
    records, label_reference, label_sha, split_sha = [], None, None, None
    for entry, path in planned_runs(root, plan):
        record, labels = inspect_run(entry, path, expected_samples,
                                     formal=bool(plan and plan.get('mode', 'formal') == 'formal'))
        if record['status'] == 'verified':
            if label_reference is None:
                label_reference = labels
                label_sha = record['label_file_sha256']
                split_sha = record['data_split_sha256']
            elif (label_reference != labels or label_sha != record['label_file_sha256']
                  or split_sha != record['data_split_sha256']):
                record['status'] = 'incomplete'
                record['issues'].append('train/validation partition or official test sample/label identities differ from other runs')
        records.append(record)
    grouped = {}
    for record in records:
        grouped.setdefault(record['variant'], []).append(record)
    groups, differences, per_class, flat_runs = [], [], [], []
    for variant, members in sorted(grouped.items()):
        valid = [record for record in members if record['status'] == 'verified']
        seeds = [record['seed'] for record in valid]
        duplicated = len(seeds) != len(set(seeds))
        group = {'variant': variant, 'expected_runs': len(members), 'verified_runs': len(valid),
                 'verified_seeds': sorted(set(seeds)), 'duplicate_seed': duplicated,
                 'status': 'complete' if valid and len(valid) == len(members) and not duplicated and plan else 'incomplete'}
        for key in METRICS:
            group[key] = descriptive(record['metrics'][key] for record in valid) if not duplicated else descriptive([])
        groups.append(group)
        for record in members:
            flat = {key: record.get(key) for key in ('variant', 'seed', 'status', 'selected_epoch', 'epochs_recorded', 'parameters', 'run_dir')}
            flat['issues'] = '; '.join(record['issues'])
            flat.update({key: record['metrics'][key] if record['metrics'] else None for key in METRICS})
            flat_runs.append(flat)
            if record['status'] != 'verified':
                continue
            run_output = output / variant / f"seed_{record['seed']}"
            run_output.mkdir(parents=True, exist_ok=True)
            write_csv(run_output / 'confusion_matrix.csv',
                      [dict(true_class=name, **dict(zip(CLASS_NAMES, row))) for name, row in zip(CLASS_NAMES, record['metrics']['confusion_matrix'])], ['true_class'] + CLASS_NAMES)
            for i, name in enumerate(CLASS_NAMES):
                per_class.append({'variant': variant, 'seed': record['seed'], 'class_id': i, 'class_name': name,
                                  'support': record['metrics']['support'][i], 'recall': record['metrics']['class_acc'][i],
                                  'f1': record['metrics']['class_f1'][i]})
            if plots:
                plot_run(record, run_output)
    # Use predeclared comparisons, paired by seed. Never choose a comparator using test results.
    comparisons = plan.get('comparisons', []) if plan else []
    if plan and not comparisons:
        comparisons = [{'target': target, 'baseline': baseline} for target, baseline in
                       [('gap_kd', 'gap_ce'), ('msc_final_kd', 'gap_kd'), ('msc_full_kd', 'msc_final_kd')]
                       if target in grouped and baseline in grouped]
    for comparison in comparisons:
        target = comparison.get('target', comparison.get('variant'))
        baseline = comparison.get('baseline')
        if any(group['duplicate_seed'] for group in groups if group['variant'] in (target, baseline)):
            continue
        target_records = {r['seed']: r for r in grouped.get(target, []) if r['status'] == 'verified'}
        base_records = {r['seed']: r for r in grouped.get(baseline, []) if r['status'] == 'verified'}
        common = sorted(set(target_records) & set(base_records))
        for key in METRICS:
            values = [target_records[s]['metrics'][key] - base_records[s]['metrics'][key] for s in common]
            differences.append({'target': target, 'baseline': baseline, 'metric': key,
                                'unit': 'percentage_points', 'paired_seeds': common,
                                **descriptive(values)})
    complete = bool(plan and plan.get('mode', 'formal') == 'formal' and records and all(group['status'] == 'complete' for group in groups))
    payload = {'schema': 'postkd.rafdb-results.v1', 'generated_at': datetime.now(timezone.utc).isoformat(),
               'experiment_root': str(root), 'plan_path': str(plan_path) if plan_path else None,
               'status': 'complete' if complete else 'incomplete', 'planned_runs': len(records),
               'verified_runs': sum(record['status'] == 'verified' for record in records),
               'metric_unit': 'percent', 'difference_unit': 'percentage_points', 'std_ddof': 1,
               'scope': 'Completeness of the declared local experiment plan, not a publication or accuracy guarantee.',
               'notes': ['No measured results are synthesized for unfinished runs.',
                         'Single-seed standard deviation is null.',
                         'Test metrics do not select checkpoints; checkpoints are selected on internal validation.',
                         'Without an experiment manifest this report is exploratory and incomplete.'],
               'groups': groups, 'comparisons': differences, 'runs': records}
    write_json(output / 'results_summary.json', payload)
    write_csv(output / 'run_metrics.csv', flat_runs,
              ['variant', 'seed', 'status', *METRICS, 'selected_epoch', 'epochs_recorded', 'parameters', 'issues', 'run_dir'])
    group_rows = []
    for group in groups:
        row = {key: group[key] for key in ('variant', 'status', 'expected_runs', 'verified_runs', 'duplicate_seed')}
        row['seeds'] = ','.join(map(str, group['verified_seeds']))
        row['std_ddof'] = 1
        for key in METRICS:
            row[f'{key}_mean'] = group[key]['mean']
            row[f'{key}_std'] = group[key]['std']
        group_rows.append(row)
    write_csv(output / 'group_metrics.csv', group_rows,
              ['variant', 'status', 'expected_runs', 'verified_runs', 'seeds', 'duplicate_seed', 'std_ddof'] +
              [f'{key}_{stat}' for key in METRICS for stat in ('mean', 'std')])
    write_csv(output / 'per_class_metrics.csv', per_class, ['variant', 'seed', 'class_id', 'class_name', 'support', 'recall', 'f1'])
    write_csv(output / 'paired_differences.csv', differences,
              ['target', 'baseline', 'metric', 'unit', 'paired_seeds', 'n', 'mean', 'std', 'std_ddof'])
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-root', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()
    result = collect_results(args.experiment_root, args.output_dir, not args.no_plots)
    print(json.dumps({key: result[key] for key in ('status', 'planned_runs', 'verified_runs')}, indent=2))
    return 0 if result['status'] == 'complete' else 2


if __name__ == '__main__':
    raise SystemExit(main())
