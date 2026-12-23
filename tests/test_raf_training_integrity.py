"""Small CPU checks of partition safety, recovery and training arithmetic."""
import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.data.dataset_rafdb_balanced import RAFDBBalancedDataset
from scripts.evaluate_mfer_checkpoint import evaluate_and_export
from scripts.training.train_mfer_distillation import parse_args, train_distillation_epoch
from scripts.training.train_mfer_optimized import (
    ExperimentLogger, evaluate, run_with_training_status,
    validate_resume_configuration, write_training_status, record_raf_partition,
    parse_args as parse_supervised_args,
)


@pytest.fixture(autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def raf_fixture(root):
    images = root / 'Image' / 'aligned'
    labels = root / 'EmoLabel' / 'list_patition_label.txt'
    images.mkdir(parents=True)
    labels.parent.mkdir(parents=True)
    rows = []
    for prefix, count in [('train', 28), ('test', 7)]:
        for index in range(count):
            name = f'{prefix}_{index:05d}.jpg'
            rows.append(f'{name} {index % 7 + 1}')
            Image.new('RGB', (8, 8)).save(images / name.replace('.jpg', '_aligned.jpg'))
    labels.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    return images, labels


def test_stratified_train_val_test_are_disjoint(tmp_path):
    raf_fixture(tmp_path)
    splits = {phase: RAFDBBalancedDataset(tmp_path, phase=phase)
              for phase in ('train', 'val', 'test')}
    names = {phase: {Path(path).name for path, _ in data.samples}
             for phase, data in splits.items()}
    assert [len(splits[p]) for p in ('train', 'val', 'test')] == [21, 7, 7]
    assert not names['train'] & names['val']
    assert not (names['train'] | names['val']) & names['test']
    assert all(count > 0 for count in splits['val'].class_counts)


def test_missing_image_is_not_silently_removed(tmp_path):
    images, _ = raf_fixture(tmp_path)
    (images / 'train_00000_aligned.jpg').unlink()
    with pytest.raises(FileNotFoundError, match='refusing a reduced dataset'):
        RAFDBBalancedDataset(tmp_path)


def test_duplicate_label_is_rejected(tmp_path):
    _, labels = raf_fixture(tmp_path)
    with labels.open('a', encoding='utf-8') as handle:
        handle.write('train_00000.jpg 1\n')
    with pytest.raises(ValueError, match='duplicate'):
        RAFDBBalancedDataset(tmp_path)


@pytest.mark.parametrize('name,label', [('test_00000_aligned.jpg', 0),
                                      ('train_00000_aligned.jpg', 6)])
def test_manifest_cannot_import_test_image_or_change_truth(tmp_path, name, label):
    raf_fixture(tmp_path)
    manifest = {'schema': 'saber-fer.raf-split.v1', 'splits': {
        'train': [{'path': f'Image/aligned/{name}', 'label': label}],
        'val': [{'path': 'Image/aligned/train_00001_aligned.jpg', 'label': 1}],
    }}
    path = tmp_path / 'split.json'
    path.write_text(json.dumps(manifest), encoding='utf-8')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(RuntimeError, match='official training image|official label'):
        RAFDBBalancedDataset(tmp_path, split_manifest=path, split_manifest_sha256=digest)


class LinearStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 7)

    def forward(self, images, return_dict=False):
        logits = self.linear(images)
        return {'logits': logits, 'scale_logits': []}


def make_args(tmp_path):
    arguments = ['train', '--save-dir', str(tmp_path), '--exp-name', 'cpu_check',
                 '--teacher-mode', 'none', '--hard-label-weight', '1',
                 '--logit-kd-weight', '0', '--branch-kd-weight', '0',
                 '--no-msc', '--no-amp', '--no-ema', '--label-smoothing', '0',
                 '--aux-loss-weight', '0', '--lr-scheduler', 'cosine',
                 '--grad-clip', '1000000', '--gradient-accumulation-steps', '2']
    with patch('sys.argv', arguments):
        args = parse_args()
    args.train_class_counts = [1] * 7
    return args


@pytest.mark.parametrize('parse', [parse_args, parse_supervised_args])
def test_small_ordinary_batch_does_not_apply_class_aware_quotas(tmp_path, parse):
    arguments = ['train', '--save-dir', str(tmp_path), '--exp-name', 'small_batch',
                 '--batch-size', '2', '--balance-method', 'none']
    if parse is parse_args:
        arguments.extend(['--teacher-mode', 'none', '--hard-label-weight', '1',
                          '--logit-kd-weight', '0', '--branch-kd-weight', '0'])
    with patch('sys.argv', arguments):
        assert parse().batch_size == 2
    arguments[arguments.index('none')] = 'class_aware_batch'
    with patch('sys.argv', arguments), pytest.raises(SystemExit):
        parse()


def test_incomplete_accumulation_group_uses_correct_scale(tmp_path):
    torch.manual_seed(7)
    model = LinearStudent()
    reference = LinearStudent()
    reference.load_state_dict(model.state_dict())
    features = torch.randn(6, 3)
    labels = torch.arange(6)
    loader = DataLoader(TensorDataset(features, labels), batch_size=2)
    args = make_args(tmp_path)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
    metrics = train_distillation_epoch(
        model, None, loader, nn.CrossEntropyLoss(), optimizer, None,
        None, None, torch.device('cpu'), args,
    )
    for start, stop in [(0, 4), (4, 6)]:
        reference_optimizer.zero_grad()
        loss = nn.functional.cross_entropy(reference(features[start:stop])['logits'], labels[start:stop])
        loss.backward()
        reference_optimizer.step()
    assert metrics['optimizer_steps'] == 2
    for actual, expected in zip(model.parameters(), reference.parameters()):
        assert torch.allclose(actual, expected, atol=1e-7)


def test_branch_kd_updates_branches_without_teacher_gradients(tmp_path):
    class MultiScaleStudent(LinearStudent):
        def __init__(self):
            super().__init__()
            self.branch = nn.Linear(3, 7)

        def forward(self, images, return_dict=False):
            result = super().forward(images, return_dict)
            result['scale_logits'] = [self.branch(images)]
            return result
    torch.manual_seed(5)
    model = MultiScaleStudent()
    teacher = nn.Linear(3, 7)
    previous_teacher = [value.detach().clone() for value in teacher.parameters()]
    previous_branch = model.branch.weight.detach().clone()
    features = torch.randn(4, 3)
    loader = DataLoader(TensorDataset(features, torch.arange(4)), batch_size=2)
    args = make_args(tmp_path)
    args.hard_label_weight, args.logit_kd_weight, args.branch_kd_weight = 0.4, 0.5, 0.1
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    result = train_distillation_epoch(model, teacher, loader, nn.CrossEntropyLoss(),
                                     optimizer, None, None, None, torch.device('cpu'), args)
    assert result['branch_kd_loss'] > 0
    assert not torch.equal(model.branch.weight, previous_branch)
    for parameter, old in zip(teacher.parameters(), previous_teacher):
        assert torch.equal(parameter, old)
        assert parameter.grad is None


def test_evaluation_loss_weights_short_last_batch_by_samples(tmp_path):
    torch.manual_seed(11)
    model = LinearStudent()
    features = torch.randn(5, 3)
    labels = torch.arange(5)
    loader = DataLoader(TensorDataset(features, labels), batch_size=4)
    expected = nn.functional.cross_entropy(model(features)['logits'], labels).item()
    metrics = evaluate(model, loader, nn.CrossEntropyLoss(), torch.device('cpu'), 7)
    dataset = SimpleNamespace(samples=[(f'test_{i}.jpg', int(label)) for i, label in enumerate(labels)])
    exported = evaluate_and_export(model, loader, dataset, torch.device('cpu'), 7, tmp_path / 'pred.csv')
    assert metrics['loss'] == pytest.approx(expected)
    assert exported['loss'] == pytest.approx(expected)


def test_failed_and_interrupted_runs_have_distinct_status(tmp_path):
    for exception, status in [(RuntimeError('broken batch'), 'failed'), (KeyboardInterrupt(), 'interrupted')]:
        args = SimpleNamespace(save_dir=str(tmp_path / status), epochs=3, resume=None)
        def failing(_args):
            raise exception
        with pytest.raises(type(exception)):
            run_with_training_status(args, failing)
        result = json.loads((Path(args.save_dir) / 'training_status.json').read_text())
        assert result['status'] == status
        assert result['completed_epochs'] == 0


def test_health_stop_is_not_relabelled_failed(tmp_path):
    args = SimpleNamespace(save_dir=str(tmp_path), epochs=3, resume=None)
    def stopped(run_args):
        write_training_status(run_args, 'health_stopped', completed_epochs=2)
        raise RuntimeError('health check stopped training')
    with pytest.raises(RuntimeError):
        run_with_training_status(args, stopped)
    assert json.loads((tmp_path / 'training_status.json').read_text())['status'] == 'health_stopped'


def test_resume_cannot_change_budget_or_split():
    args = SimpleNamespace(epochs=180, split_seed=42)
    validate_resume_configuration(args, {'epochs': 180, 'split_seed': 42})
    with pytest.raises(ValueError, match='configuration'):
        validate_resume_configuration(args, {'epochs': 179, 'split_seed': 42})


def test_resume_uses_committed_history_and_truncates_csv(tmp_path):
    logger = ExperimentLogger(tmp_path, 'resume')
    history = dict(logger.history, val_acc=[20.0, 25.0], train_loss=[1.0, 0.9])
    for filename in ('epoch_metrics.csv', 'distillation_metrics.csv'):
        (tmp_path / filename).write_text('epoch,loss\n1,1.0\n2,0.9\n3,0.8\n', encoding='utf-8')
    logger.restore_history(2, history)
    assert logger.history['val_acc'] == [20.0, 25.0]
    for filename in ('epoch_metrics.csv', 'distillation_metrics.csv'):
        with (tmp_path / filename).open(newline='') as handle:
            assert [row['epoch'] for row in csv.DictReader(handle)] == ['1', '2']


def test_resume_rejects_changed_actual_partition(tmp_path):
    raf_fixture(tmp_path / 'data')
    train = RAFDBBalancedDataset(tmp_path / 'data', phase='train')
    val = RAFDBBalancedDataset(tmp_path / 'data', phase='val')
    args = SimpleNamespace(data_dir=str(tmp_path / 'data'), val_ratio=0.15, split_seed=42, resume=None)
    record_raf_partition(args, train, val, tmp_path)
    assert hashlib.sha256((tmp_path / 'data_split.json').read_bytes()).hexdigest() == args.data_split_sha256
    args.resume = 'last_model.pth'
    train.samples = list(reversed(train.samples))
    with pytest.raises(RuntimeError, match='partition or labels changed'):
        record_raf_partition(args, train, val, tmp_path)
