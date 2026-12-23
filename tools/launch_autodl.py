"""Preview one single-GPU PostKD job; only --execute starts training.

Relative paths are resolved against code/, independent of the working directory.
The preview and resource checks use no PyTorch and do not create an experiment.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
RECIPES = {
    'rafdb_gap': 'postkd_gap_rafdb.json',
    'rafdb_gap_ce': 'postkd_gap_ce_rafdb.json',
    'rafdb': 'postkd_rafdb.json',
    'rafdb_randaugment': 'postkd_randaugment_rafdb.json',
    'affectnet7': 'postkd_affectnet7.json',
}


def resolve_path(value, root=ROOT):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', choices=RECIPES, default='rafdb_gap')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output-dir', help='Default: experiments/autodl_RECIPE_seedSEED')
    parser.add_argument('--resume', help='Explicit existing checkpoint inside output-dir')
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--gradient-accumulation-steps', type=int)
    parser.add_argument('--num-workers', type=int)
    parser.add_argument('--epochs', type=int, help='A budget override for a separately named smoke run')
    parser.add_argument('--gpu', type=int, default=0, help='Expose exactly this physical GPU')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='Explicitly start training after preflight')
    mode.add_argument('--dry-run', action='store_true', help='Preview only (the default)')
    return parser


def build_plan(args, root=ROOT):
    root = Path(root).resolve()
    recipe_path = root / 'configs' / RECIPES[args.recipe]
    recipe = json.loads(recipe_path.read_text(encoding='utf-8'))
    options = dict(recipe['trainer_args'])
    options.setdefault('teacher_mode', 'poster')
    if options['model_size'] != 'timm_starnet_s1':
        raise ValueError('AutoDL offline recipes must use timm_starnet_s1')
    for key in ('batch_size', 'gradient_accumulation_steps', 'num_workers', 'epochs'):
        value = getattr(args, key)
        if value is not None:
            if value < (0 if key == 'num_workers' else 1):
                raise ValueError(f'{key} is out of range')
            options[key] = value
    if args.gpu < 0:
        raise ValueError('gpu must be a non-negative physical GPU index')
    dataset = 'affectnet7' if options['dataset'] == 'affectnet' else 'rafdb'
    data = root / 'data' / ('AffectNet' if dataset == 'affectnet7' else 'RAF-DB')
    poster = root / 'third_party' / 'POSTER_V2'
    weights = root / 'assets' / 'starnet_s1.in1k' / 'model.safetensors'
    output = resolve_path(args.output_dir or f'experiments/autodl_{args.recipe}_seed{args.seed}', root)
    options.update(data_dir=str(data), seed=args.seed, save_dir=str(output), exp_name=output.name)
    if dataset == 'affectnet7':
        options['affectnet_root'] = str(data)
    if options['teacher_mode'] != 'none':
        teacher_name = 'affectnet-7-model_best.pth' if dataset == 'affectnet7' else 'raf-db-model_best.pth'
        options.update(poster_root=str(poster), teacher_checkpoint=str(poster / 'checkpoint' / teacher_name),
                       poster_ir_weight=str(poster / 'models' / 'ir50.pth'),
                       poster_landmark_weight=str(poster / 'models' / 'pretrain' / 'mobilefacenet_model_best.pth.tar'))
    if args.resume:
        options['resume'] = str(resolve_path(args.resume, root))
    command = [sys.executable, '-u', '-m', 'scripts.training.train_mfer_distillation']
    for key, value in options.items():
        flag = '--' + key.replace('_', '-')
        if isinstance(value, bool):
            if key == 'use_msc':
                command.append('--use-msc' if value else '--no-msc')
            elif value:
                command.append(flag)
        elif value is not None:
            command.extend([flag, str(value)])
    environment = {'POSTKD_STARNET_WEIGHTS': str(weights), 'HF_HUB_OFFLINE': '1',
                   'HF_DATASETS_OFFLINE': '1', 'CUDA_VISIBLE_DEVICES': str(args.gpu),
                   'PYTHONUNBUFFERED': '1'}
    return {'recipe': args.recipe, 'dataset': dataset, 'root': str(root),
            'options': options, 'command': command, 'environment': environment,
            'recipe_path': str(recipe_path), 'output_dir': str(output)}


def output_errors(plan):
    """Never silently replace experiments; resume requires matching metadata."""
    options = plan['options']
    output = Path(plan['output_dir'])
    errors = []
    resume = options.get('resume')
    if output.exists() and not output.is_dir():
        return [f'output-dir is not a directory: {output}']
    if not resume:
        if output.is_dir() and any(output.iterdir()):
            errors.append(f'output-dir is nonempty; use a new directory or explicit --resume: {output}')
        return errors
    checkpoint = Path(resume)
    if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
        errors.append(f'resume checkpoint missing or empty: {checkpoint}')
    if checkpoint.parent.resolve() != output.resolve():
        errors.append('resume checkpoint must belong directly to output-dir')
    config_file = output / 'run_config.json'
    if not config_file.is_file():
        errors.append(f'resume requires the original run_config.json: {config_file}')
        return errors
    try:
        previous = json.loads(config_file.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        errors.append(f'cannot read resume configuration: {exc}')
        return errors
    # Location changes are expected after uploading or restoring an instance.
    locations = {'save_dir', 'exp_name', 'data_dir', 'affectnet_root', 'poster_root',
                 'teacher_checkpoint', 'poster_ir_weight', 'poster_landmark_weight', 'resume'}
    for key, value in options.items():
        if key not in locations and previous.get(key) != value:
            errors.append(f'resume configuration differs: {key}: saved={previous.get(key)!r}, requested={value!r}')
    return errors


def resource_errors(plan):
    root = Path(plan['root'])
    options = plan['options']
    required = [Path(plan['environment']['POSTKD_STARNET_WEIGHTS'])]
    data = Path(options['data_dir'])
    if plan['dataset'] == 'rafdb':
        required.extend([data / 'EmoLabel' / 'list_patition_label.txt'])
        directories = [data / 'Image' / 'aligned']
    else:
        required.extend([data / 'labels' / 'training.csv', data / 'labels' / 'validation.csv'])
        directories = [data / 'extracted' / 'Manually_Annotated_Images']
    if options['teacher_mode'] != 'none':
        required.extend(Path(options[key]) for key in ('teacher_checkpoint', 'poster_ir_weight', 'poster_landmark_weight'))
        required.append(root / 'third_party' / 'POSTER_V2' / 'models' / 'PosterV2_7cls.py')
    errors = [f'missing or empty file: {path}' for path in required if not path.is_file() or path.stat().st_size == 0]
    errors.extend(f'missing directory: {path}' for path in directories if not path.is_dir())
    return errors


def full_preflight(plan):
    # This checker performs full data/asset validation without importing torch.
    checker_directory = str(Path(__file__).resolve().parent)
    if checker_directory not in sys.path:
        sys.path.insert(0, checker_directory)
    from check_readiness import build_report
    report = build_report(Path(plan['root']), dataset=plan['dataset'],
                          without_teacher=plan['options']['teacher_mode'] == 'none',
                          verify_images=True)
    if not report['files_ready']:
        raise ValueError('resource preflight failed: ' + json.dumps(report['errors'], ensure_ascii=False))


def require_gpu():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Training requires exactly one visible CUDA GPU. Use default preview on the local CPU.')


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args)
        problems = resource_errors(plan) + output_errors(plan)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps({'mode': 'execute' if args.execute else 'preview',
                      'recipe': args.recipe, 'output_dir': plan['output_dir'],
                      'environment': plan['environment'], 'problems': problems},
                     ensure_ascii=False, indent=2))
    print(shlex.join(plan['command']))
    if not args.execute:
        print('Preview only. No training or output directory was created.')
        return 0
    if problems:
        parser.error('resolve the reported problems before --execute')
    try:
        full_preflight(plan)
        os.environ.update(plan['environment'])
        require_gpu()
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    subprocess.run(plan['command'], cwd=plan['root'], env=os.environ.copy(), check=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
