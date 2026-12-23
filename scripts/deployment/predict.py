"""Predict expressions in aligned face images using only a PostKD student."""
import argparse
import json
from pathlib import Path

from PIL import Image
import torch

from .common import CLASS_NAMES, StudentLogits, load_student, load_torchscript, preprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--format', choices=['state_dict', 'torchscript'], default='state_dict')
    parser.add_argument('--image', type=Path, nargs='+', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.format == 'torchscript':
        model = load_torchscript(args.checkpoint, args.device)
    else:
        student, _ = load_student(args.checkpoint, args.config, args.device)
        model = StudentLogits(student).eval()
    transform = preprocess()
    results = []
    with torch.inference_mode():
        for path in args.image:
            with Image.open(path) as image:
                tensor = transform(image.convert('RGB')).unsqueeze(0).to(args.device)
            logits = model(tensor).float()
            if tuple(logits.shape) != (1, 7) or not torch.isfinite(logits).all():
                raise RuntimeError('student output is nonfinite or has an unexpected shape')
            probabilities = logits.softmax(-1)[0].cpu().tolist()
            index = int(logits.argmax(-1).item())
            results.append({'image': str(path), 'class_id': index,
                            'expression': CLASS_NAMES[index],
                            'probabilities': dict(zip(CLASS_NAMES, probabilities))})
    text = json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        if args.output.exists():
            parser.error('output already exists')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
