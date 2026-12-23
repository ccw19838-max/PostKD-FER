import pytest
import torch

from tools.benchmark_student import benchmark, percentile, resolve_device


def test_short_cpu_benchmark_records_scope_and_preserves_source(tmp_path, monkeypatch):
    from scripts.deployment import common

    class TinyStudent(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = torch.nn.Linear(3, 7)

        def forward(self, images, return_dict=True):
            return {'logits': self.head(images.mean((2, 3)))}

    student = TinyStudent().eval()
    source = tmp_path / 'fixture.bin'
    source.write_bytes(b'synthetic checkpoint fixture; not a trained FER model')
    monkeypatch.setattr(common, 'load_student', lambda *_args: (student, {}))
    payload = benchmark(source, device='cpu', threads=1, warmup=1, repeats=2)
    assert payload['checkpoint_unchanged'] is True
    assert payload['training_performed'] is False
    assert payload['accuracy_evaluated'] is False
    assert payload['latency_ms']['p95'] >= payload['latency_ms']['p50'] > 0
    assert payload['peak_cuda_allocated_bytes'] is None
    assert payload['parameters'] == 28


def test_invalid_or_unavailable_hardware_is_not_silently_replaced(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(RuntimeError, match='no CPU fallback'):
        benchmark(tmp_path / 'missing.pth', device='cuda', warmup=1, repeats=2)
    with pytest.raises(ValueError, match='at least two'):
        benchmark(tmp_path / 'missing.pth', repeats=1)


def test_percentile_interpolates_small_sample():
    assert percentile([1, 3], 0.5) == 2
    assert percentile([1, 3], 0.95) == pytest.approx(2.9)


@pytest.mark.parametrize(('requested', 'index'), [('cuda', 2), ('cuda:0', 0)])
def test_cuda_device_index_is_resolved_before_selection_without_gpu_execution(monkeypatch, requested, index):
    selected = []
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 2)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda device: selected.append(device))
    device = resolve_device(torch, requested)
    assert device == torch.device('cuda', index)
    assert selected == [device]
    assert device.index is not None
