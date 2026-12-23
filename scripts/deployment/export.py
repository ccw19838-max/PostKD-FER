"""Export the trained student without teacher or optimizer state.

Exports are verified against the original model on multiple batch sizes and
optionally an actual aligned face image. This is numerical equivalence, not
an accuracy test or evidence that the source checkpoint has been trained.
ONNX is optional and needs requirements-deployment.txt. Outputs use FP32 and
224x224 input; only the batch dimension is dynamic for ONNX.
"""
import argparse
import inspect
import io
import json
from pathlib import Path
import uuid

import torch
from PIL import Image

from .common import CLASS_NAMES, INPUT_SPEC, StudentLogits, load_student, load_torchscript, preprocess, sha256


def export_student(checkpoint_path, output_path, config_path=None, format='torchscript',
                   verify_batches=(1, 2), verify_image=None):
    output_path = Path(output_path)
    metadata_path = output_path.with_suffix(output_path.suffix + '.json')
    if output_path.exists() or metadata_path.exists():
        raise FileExistsError('export output or metadata already exists')
    if format not in ('torchscript', 'state_dict', 'onnx'):
        raise ValueError('unsupported export format')
    verify_batches = tuple(dict.fromkeys(int(value) for value in verify_batches))
    if not verify_batches or any(value < 1 or value > 32 for value in verify_batches):
        raise ValueError('verification batch sizes must be between 1 and 32')
    source_sha = sha256(checkpoint_path)
    student, config = load_student(checkpoint_path, config_path, 'cpu')
    wrapper = StudentLogits(student).eval()
    generator = torch.Generator().manual_seed(42)
    samples = [(f'random_batch_{batch}', torch.randn(batch, 3, 224, 224, generator=generator)) for batch in verify_batches]
    image_sha = None
    if verify_image is not None:
        with Image.open(verify_image) as image:
            samples.append(('aligned_face_image', preprocess()(image.convert('RGB')).unsqueeze(0)))
        image_sha = sha256(verify_image)
    sample = samples[0][1]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + f'.{uuid.uuid4().hex}.tmp')
    checks = []
    try:
        if format == 'torchscript':
            exported = torch.jit.trace(wrapper, sample, check_trace=True,
                                       check_inputs=[(value,) for _, value in samples[1:]])
            with temporary.open('wb') as handle:
                torch.jit.save(exported, handle)
            evaluator = load_torchscript(temporary)
        elif format == 'state_dict':
            torch.save({'format': 'postkd.student.v1', 'state_dict': student.state_dict(),
                        'config': config, 'class_names': CLASS_NAMES,
                        'input_spec': INPUT_SPEC}, temporary)
            restored, _ = load_student(temporary)
            evaluator = StudentLogits(restored).eval()
        else:
            try:
                import onnx
                import onnxruntime as ort
            except ImportError as error:
                raise RuntimeError('install requirements-deployment.txt to export/verify ONNX') from error
            kwargs = {}
            if 'dynamo' in inspect.signature(torch.onnx.export).parameters:
                kwargs['dynamo'] = False
            onnx_buffer = io.BytesIO()
            torch.onnx.export(wrapper, sample, onnx_buffer, opset_version=17,
                              input_names=['images'], output_names=['logits'],
                              dynamic_axes={'images': {0: 'batch'}, 'logits': {0: 'batch'}},
                              **kwargs)
            onnx_bytes = onnx_buffer.getvalue()
            temporary.write_bytes(onnx_bytes)
            onnx.checker.check_model(onnx.load_model_from_string(onnx_bytes))
            session = ort.InferenceSession(onnx_bytes, providers=['CPUExecutionProvider'])

            def evaluator(value):
                return torch.from_numpy(session.run(['logits'], {'images': value.numpy()})[0])

        with torch.inference_mode():
            for name, value in samples:
                reference = wrapper(value)
                actual = evaluator(value)
                if tuple(actual.shape) != (len(value), 7) or not torch.isfinite(actual).all() or not torch.isfinite(reference).all():
                    raise RuntimeError('exported prediction is nonfinite or has an unexpected shape')
                torch.testing.assert_close(actual, reference,
                                           rtol=0 if format == 'state_dict' else 1e-4,
                                           atol=0 if format == 'state_dict' else 1e-5)
                checks.append({'input': name, 'shape': list(value.shape),
                               'max_abs_logit_difference': float((actual - reference).abs().max())})
        if sha256(checkpoint_path) != source_sha:
            raise RuntimeError('source checkpoint changed during export')
        temporary.replace(output_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    metadata = {'format': format, 'teacher_required': False, 'precision': 'float32',
                'class_names': CLASS_NAMES, 'input_spec': INPUT_SPEC,
                'parameters': sum(parameter.numel() for parameter in student.parameters()),
                'source_checkpoint_sha256': source_sha,
                'export_sha256': sha256(output_path),
                'verification': {'scope': 'numerical prediction equivalence; not a FER accuracy evaluation',
                                 'batch_sizes': list(verify_batches), 'checks': checks,
                                 'aligned_face_image_sha256': image_sha,
                                 'max_abs_logit_difference': max(item['max_abs_logit_difference'] for item in checks)}}
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--format', choices=['torchscript', 'onnx', 'state_dict'], default='torchscript')
    parser.add_argument('--verify-batches', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--verify-image', type=Path, help='optional already aligned/cropped face image')
    parser.add_argument('--threads', type=int, default=4, help='CPU threads for export verification')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    metadata = export_student(args.checkpoint, args.output, args.config, args.format,
                              args.verify_batches, args.verify_image)
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
