"""Exercise evidence integrity with deliberately synthetic tiny CSV fixtures."""
import csv
import hashlib
import json
import math

import pytest

from tools.collect_rafdb_results import CLASS_NAMES, collect_results, descriptive, metrics_from_confusion


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def make_run(root, variant='gap_ce', seed=42, wrong=0):
    directory = root / f'{variant}_seed{seed}'
    save_json(directory / 'data_split.json', {'train': ['synthetic_train_id'], 'validation': ['synthetic_val_id']})
    split_sha = hashlib.sha256((directory / 'data_split.json').read_bytes()).hexdigest()
    save_json(directory / 'run_config.json', {'seed': seed, 'model_size': 'synthetic_test_fixture', 'use_msc': False,
              'epochs': 2, 'label_file_sha256': 'fixture_labels_hash', 'data_split_sha256': split_sha})
    save_json(directory / 'training_status.json', {'status': 'completed', 'requested_epochs': 2, 'completed_epochs': 2,
              'best_checkpoint_sha256': 'fixture_checkpoint_hash'})
    save_json(directory / 'best_metrics.json', {'epoch': 1, 'selection_metric': 'accuracy', 'validation': {'accuracy': 1}})
    save_json(directory / 'training_history.json', {'train_loss': [2, 1], 'val_loss': [2, 1], 'train_acc': [20, 30], 'val_acc': [20, 30]})
    matrix = [[0] * 7 for _ in range(7)]
    with (directory / 'official_test_predictions.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['sample_id', 'true_label', 'predicted_label'])
        writer.writeheader()
        for label in range(7):
            predicted = (label + 1) % 7 if label < wrong else label
            matrix[label][predicted] += 1
            writer.writerow({'sample_id': f'test_{label:05d}_aligned.jpg', 'true_label': label, 'predicted_label': predicted})
    metrics = metrics_from_confusion(matrix)
    save_json(directory / 'official_test_metrics.json', {'samples': 7, 'class_names': CLASS_NAMES,
              'selected_epoch': 1, 'checkpoint_sha256': 'fixture_checkpoint_hash',
              'label_file_sha256': 'fixture_labels_hash', 'metrics': metrics})
    return {'recipe': variant, 'seed': seed, 'relative_dir': directory.name}, directory


def test_mean_std_pairs_and_confusion_are_derived_from_predictions(tmp_path):
    entries = []
    for seed, wrong in [(42, 1), (2026, 2)]:
        entries.append(make_run(tmp_path, 'gap_ce', seed, wrong)[0])
        entries.append(make_run(tmp_path, 'gap_kd', seed, 0)[0])
    save_json(tmp_path / 'suite_manifest.json', {'mode': 'formal', 'runs': entries})
    result = collect_results(tmp_path, plots=False, expected_samples=7)
    assert result['status'] == 'complete'
    assert result['verified_runs'] == 4
    baseline = next(g for g in result['groups'] if g['variant'] == 'gap_ce')
    assert baseline['accuracy']['mean'] == pytest.approx(550 / 7)
    assert baseline['accuracy']['std'] == pytest.approx(100 / 7 / math.sqrt(2))
    assert result['std_ddof'] == 1
    accuracy_difference = next(r for r in result['comparisons'] if r['metric'] == 'accuracy')
    assert accuracy_difference['paired_seeds'] == [42, 2026]
    assert accuracy_difference['mean'] == pytest.approx(150 / 7)
    assert (tmp_path / 'summary' / 'gap_ce' / 'seed_42' / 'confusion_matrix.csv').exists()


def test_missing_seed_does_not_create_a_completed_paper_result(tmp_path):
    entry, _ = make_run(tmp_path)
    save_json(tmp_path / 'suite_manifest.json', {'mode': 'formal', 'runs': [entry,
              {'recipe': 'gap_ce', 'seed': 2026, 'relative_dir': 'gap_ce_seed2026'}]})
    result = collect_results(tmp_path, plots=False, expected_samples=7)
    assert result['status'] == 'incomplete'
    assert result['verified_runs'] == 1
    assert result['groups'][0]['accuracy']['std'] is None
    assert result['runs'][1]['metrics'] is None


@pytest.mark.parametrize('corruption', ['metric', 'duplicate_sample', 'wrong_epoch', 'unfinished_training', 'different_class_order', 'changed_split'])
def test_corrupted_evidence_is_excluded(tmp_path, corruption):
    entry, directory = make_run(tmp_path)
    save_json(tmp_path / 'suite_manifest.json', {'mode': 'formal', 'runs': [entry]})
    path = directory / 'official_test_metrics.json'
    payload = json.loads(path.read_text())
    if corruption == 'metric':
        payload['metrics']['accuracy'] = 99
    elif corruption == 'wrong_epoch':
        payload['selected_epoch'] = 2
    elif corruption == 'different_class_order':
        payload['class_names'] = list(reversed(CLASS_NAMES))
    elif corruption == 'duplicate_sample':
        with (directory / 'official_test_predictions.csv').open('a', encoding='utf-8') as handle:
            handle.write('test_00000_aligned.jpg,0,0\n')
    elif corruption == 'unfinished_training':
        save_json(directory / 'training_status.json', {'status': 'interrupted', 'best_checkpoint_sha256': 'fixture_checkpoint_hash'})
    elif corruption == 'changed_split':
        save_json(directory / 'data_split.json', {'train': ['changed_id']})
    save_json(path, payload)
    result = collect_results(tmp_path, plots=False, expected_samples=7)
    assert result['status'] == 'incomplete'
    assert result['verified_runs'] == 0
    assert result['runs'][0]['issues']


def test_smoke_and_unplanned_results_are_never_formal_complete(tmp_path):
    entry, _ = make_run(tmp_path)
    assert collect_results(tmp_path, plots=False, expected_samples=7)['status'] == 'incomplete'
    save_json(tmp_path / 'suite_manifest.json', {'mode': 'smoke', 'runs': [entry]})
    assert collect_results(tmp_path, plots=False, expected_samples=7)['status'] == 'incomplete'


def test_absent_classes_have_defined_zero_recall_and_f1():
    matrix = [[0] * 7 for _ in range(7)]
    matrix[0][0] = 1
    result = metrics_from_confusion(matrix)
    assert result['accuracy'] == 100
    assert result['mean_class_acc'] == pytest.approx(100 / 7)
    assert result['macro_f1'] == pytest.approx(100 / 7)
    assert descriptive([85])['std'] is None


def test_plot_outputs_are_produced_for_verified_run(tmp_path):
    pytest.importorskip('matplotlib')
    entry, _ = make_run(tmp_path)
    save_json(tmp_path / 'suite_manifest.json', {'mode': 'formal', 'runs': [entry]})
    collect_results(tmp_path, plots=True, expected_samples=7)
    output = tmp_path / 'summary' / 'gap_ce' / 'seed_42'
    assert (output / 'confusion_matrix.png').stat().st_size > 1000
    assert (output / 'training_curves.png').stat().st_size > 1000


@pytest.mark.parametrize('corruption', ['truncated_history', 'short_completed', 'early_stopped', 'requested_vs_config', 'missing_budget'])
def test_fixed_budget_collection_rejects_short_or_inconsistent_training(tmp_path, corruption):
    entry, directory = make_run(tmp_path)
    save_json(tmp_path / 'suite_manifest.json', {'mode': 'formal', 'runs': [entry]})
    status = json.loads((directory / 'training_status.json').read_text())
    if corruption == 'truncated_history':
        save_json(directory / 'training_history.json', {'train_loss': [1], 'val_loss': [1]})
    elif corruption == 'short_completed':
        status['completed_epochs'] = 1
    elif corruption == 'early_stopped':
        status.update(status='early_stopped', completed_epochs=1)
        save_json(directory / 'training_history.json', {'train_loss': [1], 'val_loss': [1]})
    elif corruption == 'requested_vs_config':
        status.update(requested_epochs=180, completed_epochs=180)
    elif corruption == 'missing_budget':
        del status['requested_epochs']
    save_json(directory / 'training_status.json', status)
    result = collect_results(tmp_path, plots=False, expected_samples=7)
    assert result['status'] == 'incomplete'
    assert result['verified_runs'] == 0


def test_suite_plan_and_committed_run_manifest_must_match(tmp_path):
    entry, directory = make_run(tmp_path)
    entry['plan_sha256'] = 'suite_plan_hash'
    save_json(tmp_path / 'suite_manifest.json', {'mode': 'formal', 'runs': [entry]})
    save_json(directory / 'run_manifest.json', {'plan_sha256': 'different_plan', 'artifacts': {}})
    result = collect_results(tmp_path, plots=False, expected_samples=7)
    assert result['verified_runs'] == 0
    assert 'plan SHA' in result['runs'][0]['issues'][0]
