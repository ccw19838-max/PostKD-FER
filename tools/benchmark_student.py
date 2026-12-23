"""Benchmark batch-one FP32 student inference on an explicitly chosen device.

Timing covers a preallocated, already-normalized tensor forward pass only.
Image decoding, face detection, preprocessing and host/device transfer are
excluded. These numbers describe this host and must not be reused as another
device's latency. This tool never trains or changes the source checkpoint.
"""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        raise ValueError('cannot compute a percentile without samples')
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def resolve_device(torch_module, device):
    """Resolve bare cuda to an indexed device before CUDA's set_device call."""
    requested = torch_module.device(device)
    if requested.type not in ('cpu', 'cuda'):
        raise ValueError('benchmark device must be cpu or cuda[:index]')
    if requested.type == 'cuda':
        if not torch_module.cuda.is_available():
            raise RuntimeError('CUDA was requested but is unavailable; no CPU fallback is allowed')
        if requested.index is None:
            requested = torch_module.device('cuda', torch_module.cuda.current_device())
        torch_module.cuda.set_device(requested)
    return requested


def benchmark(checkpoint, config=None, device='cpu', threads=4, warmup=30, repeats=200, with_macs=False):
    if threads < 1 or warmup < 1 or repeats < 2:
        raise ValueError('threads and warmup must be positive; repeats must be at least two')
    import torch
    from scripts.deployment.common import INPUT_SPEC, StudentLogits, load_student, sha256
    requested_device = resolve_device(torch, device)
    torch.set_num_threads(threads)
    # Make precision explicit: default FP32 and no TF32 shortcut for fair comparisons.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoint = Path(checkpoint).resolve()
    before_sha = sha256(checkpoint)
    student, _ = load_student(checkpoint, config, requested_device)
    wrapper = StudentLogits(student).eval()
    sample = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(42)).to(requested_device)
    cuda = requested_device.type == 'cuda'
    with torch.inference_mode():
        for _ in range(warmup):
            output = wrapper(sample)
        if not torch.isfinite(output).all() or tuple(output.shape) != (1, 7):
            raise RuntimeError('student output is nonfinite or has an unexpected shape')
        if cuda:
            torch.cuda.synchronize(requested_device)
            torch.cuda.reset_peak_memory_stats(requested_device)
        values = []
        for _ in range(repeats):
            if cuda:
                torch.cuda.synchronize(requested_device)
            start = time.perf_counter_ns()
            output = wrapper(sample)
            if cuda:
                torch.cuda.synchronize(requested_device)
            values.append((time.perf_counter_ns() - start) / 1_000_000)
    peak_allocated = torch.cuda.max_memory_allocated(requested_device) if cuda else None
    peak_reserved = torch.cuda.max_memory_reserved(requested_device) if cuda else None
    macs = None
    macs_note = 'Not requested.'
    if with_macs:
        try:
            from thop import profile
            with torch.inference_mode():
                macs, _ = profile(wrapper, inputs=(sample,), verbose=False)
            macs = int(macs)
            macs_note = 'THOP operator estimate for batch 1. MACs are not FLOPs; unsupported operators may be excluded.'
        except ImportError as error:
            raise RuntimeError('--with-macs requires the optional thop package') from error
    if sha256(checkpoint) != before_sha:
        raise RuntimeError('source checkpoint changed while benchmarking')
    hardware = {'platform': platform.platform(), 'machine': platform.machine(),
                'cpu': platform.processor(), 'python': platform.python_version(),
                'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
                'cudnn': torch.backends.cudnn.version(), 'device': str(requested_device),
                'cpu_threads': torch.get_num_threads(), 'gpu': None}
    if cuda:
        properties = torch.cuda.get_device_properties(requested_device)
        hardware['gpu'] = {'name': properties.name, 'total_memory_bytes': properties.total_memory,
                           'compute_capability': f'{properties.major}.{properties.minor}'}
    return {'schema': 'postkd.student-benchmark.v1', 'measured_at': datetime.now(timezone.utc).isoformat(),
            'source_checkpoint_sha256': before_sha, 'checkpoint_unchanged': True,
            'teacher_required': False, 'batch_size': 1, 'precision': 'float32', 'tf32': False,
            'input_spec': INPUT_SPEC, 'warmup_iterations': warmup, 'measured_iterations': repeats,
            'timing_scope': 'student forward only; preallocated device tensor; includes Python dispatch and CUDA synchronization',
            'hardware': hardware, 'latency_ms': {'mean': statistics.mean(values),
                'std': statistics.stdev(values), 'std_ddof': 1, 'p50': percentile(values, 0.5),
                'p95': percentile(values, 0.95), 'min': min(values), 'max': max(values)},
            'timing_samples_ms': values, 'parameters': sum(p.numel() for p in student.parameters()),
            'checkpoint_size_bytes': checkpoint.stat().st_size,
            'peak_cuda_allocated_bytes': peak_allocated, 'peak_cuda_reserved_bytes': peak_reserved,
            'cuda_memory_scope': 'PyTorch allocator peak including resident model and input; not total nvidia-smi usage' if cuda else None,
            'macs': macs, 'macs_note': macs_note,
            'accuracy_evaluated': False, 'training_performed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--device', required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--warmup', type=int, default=30)
    parser.add_argument('--repeats', type=int, default=200)
    parser.add_argument('--with-macs', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; choose a new benchmark file')
    payload = benchmark(args.checkpoint, args.config, args.device, args.threads, args.warmup, args.repeats, args.with_macs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'latency_ms': payload['latency_ms'], 'parameters': payload['parameters'],
                      'output': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
