"""Compare user-supplied data or third-party weights with the reference file versions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('subset', choices=('all', 'rafdb', 'ferplus', 'teacher'), nargs='?', default='all')
    args = parser.parse_args()
    hashes = json.loads((ROOT / 'reference/input_sha256.json').read_text(encoding='utf-8'))
    failures = 0
    for key, expected in sorted(hashes.items()):
        if args.subset == 'rafdb' and key.startswith('data/FERPlus/'):
            continue
        if args.subset == 'ferplus' and not key.startswith('data/FERPlus/'):
            continue
        if args.subset == 'teacher' and not key.startswith('third_party/'):
            continue
        p = ROOT / key
        status = 'MISSING' if not p.is_file() else ('OK' if digest(p) == expected else 'DIFFERENT')
        failures += int(status != 'OK')
        print(f'{status:10} {key}')
    if failures:
        raise SystemExit('Review differing files before use. CSV line endings can change a digest.')


if __name__ == '__main__':
    main()
