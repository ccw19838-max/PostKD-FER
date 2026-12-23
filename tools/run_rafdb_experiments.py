#!/usr/bin/env python3
"""Preview or execute portable RAF-DB experiments, evaluation and student export.

Default is a read-only preview. --execute requires one visible CUDA GPU and a
complete local RAF-DB/teacher/backbone bundle. There are no download fallbacks.
Smoke runs use a separate directory and never evaluate the official test set.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import socket
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))
from launch_autodl import full_preflight, require_gpu, resource_errors

SCHEMA = 'postkd.rafdb-suite.v1'
LOCATION_KEYS = {'data_dir', 'save_dir', 'exp_name', 'poster_root',
                 'teacher_checkpoint', 'poster_ir_weight', 'poster_landmark_weight', 'resume', 'split_manifest'}


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def inside_root(value, root):
    value = Path(value)
    path = value.resolve() if value.is_absolute() else (root / value).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError('experiment-root must be a subdirectory inside the portable code directory')
    return path


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', choices=['core', 'ablation'], default='core')
    parser.add_argument('--include-dkd', action='store_true', help='Add the prespecified GAP DKD comparator (three formal runs)')
    parser.add_argument('--smoke', action='store_true', help='Two epochs and seed 42 to cover backbone unfreezing; separate outputs, no official test')
    parser.add_argument('--experiment-root', help='Default formal root: experiments/rafdb_paper (core can be extended to ablation with --resume-existing); smoke has its own root')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=2)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--resume-existing', action='store_true', help='Verify the saved manifest, resume interrupted training, or skip verified completed runs')
    parser.add_argument('--clear-stale-lock', action='store_true', help='After checking no process is training this suite, remove a stale suite lock')
    parser.add_argument('--execute', action='store_true', help='Run preflight, train, evaluate and export; default is preview only')
    return parser


def trainer_command(options):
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
    return command


def build_plan(args, root=ROOT):
    root = Path(root).resolve()
    if args.batch_size < 1 or args.gradient_accumulation_steps < 1 or args.num_workers < 0 or args.gpu < 0:
        raise ValueError('batch size/accumulation must be positive; workers and GPU index cannot be negative')
    specification = read_json(root / 'configs/rafdb_experiments.json')
    variants = list(specification['suites'][args.suite])
    if args.include_dkd:
        variants.append('gap_dkd')
    mode = 'smoke' if args.smoke else 'formal'
    default_name = ('rafdb_smoke_' + args.suite + ('_dkd' if args.include_dkd else '')) if args.smoke else 'rafdb_paper'
    experiment_root = inside_root(args.experiment_root or f'experiments/{default_name}', root)
    split_manifest = root / 'reports/rafdb_split_manifest.json'
    if not split_manifest.is_file():
        raise ValueError('reports/rafdb_split_manifest.json is missing; run python tools/prepare_rafdb_split.py locally first')
    split_sha = sha256(split_manifest)
    seeds = [42] if args.smoke else specification['seeds']
    environment = {'POSTKD_STARNET_WEIGHTS': str(root / 'assets/starnet_s1.in1k/model.safetensors'),
                   'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
                   'CUDA_VISIBLE_DEVICES': str(args.gpu), 'PYTHONUNBUFFERED': '1',
                   'PYTHONHASHSEED': '42', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}
    runs = []
    for variant in variants:
        for seed in seeds:
            run_id = f'{variant}_seed{seed}'
            output = experiment_root / run_id
            options = dict(specification['common'])
            options.update(specification['recipes'][variant]['overrides'])
            options.update(batch_size=args.batch_size,
                           gradient_accumulation_steps=args.gradient_accumulation_steps,
                           num_workers=args.num_workers, seed=seed)
            if args.smoke:
                options.update(epochs=2, warmup_epochs=0, patience=3)
            options.update(data_dir=str(root / 'data/RAF-DB'), save_dir=str(output), exp_name=run_id,
                           split_manifest=str(split_manifest), split_manifest_sha256=split_sha)
            if options['teacher_mode'] != 'none':
                poster = root / 'third_party/POSTER_V2'
                options.update(poster_root=str(poster),
                               teacher_checkpoint=str(poster / 'checkpoint/raf-db-model_best.pth'),
                               poster_ir_weight=str(poster / 'models/ir50.pth'),
                               poster_landmark_weight=str(poster / 'models/pretrain/mobilefacenet_model_best.pth.tar'))
            semantic = {key: value for key, value in options.items() if key not in LOCATION_KEYS}
            plan_hash = object_hash({'mode': mode, 'options': semantic})
            runs.append({'id': run_id, 'recipe': variant, 'variant': variant, 'seed': seed,
                         'relative_dir': run_id, 'run_dir': run_id, 'plan_sha256': plan_hash,
                         'description': specification['recipes'][variant]['description'],
                         'options': options, 'command': trainer_command(options),
                         'root': str(root), 'dataset': 'rafdb', 'environment': environment,
                         'output_dir': str(output)})
    comparisons = [item for item in specification['comparisons']
                   if item['target'] in variants and item['baseline'] in variants]
    manifest = {'schema': SCHEMA, 'suite': args.suite, 'mode': mode,
                'include_dkd': args.include_dkd, 'seeds': seeds,
                'split_seed': 42, 'selection': 'internal_validation_accuracy_only',
                'official_test': 'not_evaluated_in_smoke' if args.smoke else 'once_per_validation_selected_model',
                'comparisons': comparisons,
                'runs': [{key: run[key] for key in ('id', 'recipe', 'variant', 'seed', 'relative_dir', 'run_dir', 'plan_sha256', 'description')}
                         for run in runs]}
    return {'root': root, 'experiment_root': experiment_root, 'runs': runs,
            'environment': environment, 'manifest': manifest, 'mode': mode}


def input_fingerprint(plan):
    """Bind resume to content, not machine-specific absolute locations."""
    root = plan['root']
    files = {root / 'configs/rafdb_experiments.json', root / 'reports/rafdb_split_manifest.json'}
    files.update(root.glob('scripts/**/*.py'))
    files.update(root.glob('third_party/POSTER_V2/models/**/*.py'))
    for name in ('run_rafdb_experiments.py', 'launch_autodl.py', 'check_readiness.py',
                 'benchmark_student.py', 'collect_rafdb_results.py', 'prepare_rafdb_split.py'):
        files.add(root / 'tools' / name)
    files.update(root.glob('requirements*.txt'))
    files.add(root / 'data/RAF-DB/EmoLabel/list_patition_label.txt')
    labels = (root / 'data/RAF-DB/EmoLabel/list_patition_label.txt').read_text(encoding='utf-8-sig')
    for line in labels.splitlines():
        if line.strip():
            name = line.split()[0].replace('.jpg', '_aligned.jpg')
            files.add(root / 'data/RAF-DB/Image/aligned' / name)
    for run in plan['runs']:
        files.add(Path(run['environment']['POSTKD_STARNET_WEIGHTS']))
        for key in ('teacher_checkpoint', 'poster_ir_weight', 'poster_landmark_weight'):
            if key in run['options']:
                files.add(Path(run['options'][key]))
    inventory = {path.relative_to(root).as_posix(): sha256(path)
                 for path in sorted(files)}
    return {'sha256': object_hash(inventory), 'files': inventory}


def config_errors(run):
    path = Path(run['output_dir']) / 'run_config.json'
    if not path.is_file():
        return ['run_config.json is missing']
    saved = read_json(path)
    return [f'{key}: saved={saved.get(key)!r}; requested={value!r}'
            for key, value in run['options'].items()
            if key not in LOCATION_KEYS and saved.get(key) != value]


def checked_training_status(run, allow_incomplete=False):
    directory = Path(run['output_dir'])
    status = read_json(directory / 'training_status.json')
    completed = status.get('status') in ('completed', 'early_stopped')
    if not allow_incomplete and not completed:
        raise ValueError(f"training is not complete: {status.get('status')}")
    requested = run['options']['epochs']
    if status.get('requested_epochs') != requested:
        raise ValueError('training status epoch budget differs from the planned experiment')
    if completed and status.get('completed_epochs') != requested:
        raise ValueError('fixed-budget suite requires all planned epochs; early stopping cannot be reported as a full-budget result')
    required = [('last_checkpoint_sha256', 'last_model.pth')]
    if completed:
        required.append(('best_checkpoint_sha256', 'best_model.pth'))
    for key, filename in required:
        digest = status.get(key)
        path = directory / filename
        if not digest or not path.is_file() or sha256(path) != digest:
            raise ValueError(f'{filename} is missing, uncommitted, or has a different SHA-256 from training_status.json; '
                             'preserve this run and inspect/restore a matching checkpoint and status backup before resuming; '
                             'do not delete a checkpoint to force a fresh start')
    return status


def verify_artifacts(directory, artifacts):
    for name, expected in artifacts.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()):
            raise ValueError(f'artifact path escapes run: {name}')
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f'artifact missing or changed since completion: {name}')


def restart_uncommitted_zero_epoch_run(run, manifest):
    """Preserve an initial failed attempt only when there is nothing to resume.

    A matching config and an explicit zero committed epoch count are required.
    Even an unexpected final checkpoint blocks this path: it must never turn a
    damaged/missing status record into permission to replace model evidence.
    """
    directory = Path(run['output_dir']).resolve()
    status_path = directory / 'training_status.json'
    if not status_path.is_file():
        return False
    status = read_json(status_path)
    if (status.get('status') not in ('failed', 'interrupted', 'running')
            or type(status.get('completed_epochs')) is not int
            or status['completed_epochs'] != 0
            or status.get('requested_epochs') != run['options']['epochs']):
        return False
    if manifest.get('artifacts') or status.get('last_checkpoint_sha256') or status.get('best_checkpoint_sha256'):
        return False
    if any(path.is_file() and path.suffix.lower() in ('.pth', '.pt', '.ckpt', '.safetensors')
           for path in directory.iterdir()):
        return False
    # Only this managed run is moved; sibling completed runs are untouched.
    candidates = [path for path in directory.iterdir() if path.name not in ('run_manifest.json', 'recovery')]
    for path in candidates:
        if not path.resolve().is_relative_to(directory):
            raise ValueError('zero-epoch recovery refuses a file/link outside the managed run directory')
    recovery = directory / 'recovery' / ('zero_epoch_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    recovery.mkdir(parents=True)
    relative = recovery.relative_to(directory).as_posix()
    write_json(recovery / 'run_manifest_before_restart.json', manifest)
    for path in candidates:
        path.rename(recovery / path.name)
    for command in manifest.get('commands', []):
        if command.get('log', '').startswith('logs/'):
            command['log'] = relative + '/' + command['log']
    manifest.setdefault('restarts', []).append({
        'at': now(), 'reason': 'zero committed epochs and no checkpoint; initial attempt preserved',
        'previous_status': status['status'], 'recovery_directory': relative,
        'preserved_entries': [path.name for path in candidates],
    })
    manifest.update(status='planned', updated_at=now())
    write_json(directory / 'run_manifest.json', manifest)
    return True


def archive_uncommitted_stage(directory, stage, names, manifest, reason):
    """Preserve partial/corrupt uncommitted output before retrying that stage."""
    if any(name in manifest['artifacts'] for name in names):
        raise ValueError(f'committed {stage} artifact is invalid or incomplete; refusing to replace evidence')
    directory = directory.resolve()
    existing = [directory / name for name in names if (directory / name).exists()]
    for path in existing:
        if not path.resolve().is_relative_to(directory):
            raise ValueError('stage recovery refuses an output/link outside the managed run directory')
    recovery = directory / 'recovery' / (stage + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    recovery.mkdir(parents=True)
    for path in existing:
        path.rename(recovery / path.name)
    manifest.setdefault('stage_recoveries', []).append({
        'stage': stage, 'at': now(), 'reason': reason,
        'recovery_directory': recovery.relative_to(directory).as_posix(),
        'preserved_files': [path.name for path in existing],
    })
    write_json(directory / 'run_manifest.json', manifest)


def stage_command(run, stage):
    directory, root = Path(run['output_dir']), Path(run['root'])
    checkpoint = directory / 'best_model.pth'
    if stage == 'evaluate':
        return [sys.executable, '-u', '-m', 'scripts.evaluate_mfer_checkpoint',
                '--run-dir', str(directory), '--checkpoint', str(checkpoint),
                '--data-dir', str(root / 'data/RAF-DB'), '--output', str(directory / 'official_test_metrics.json'),
                '--predictions-output', str(directory / 'official_test_predictions.csv'),
                '--batch-size', str(run['options']['batch_size']), '--num-workers', str(run['options']['num_workers'])]
    if stage in ('state_dict', 'torchscript'):
        filename = 'student_state.pth' if stage == 'state_dict' else 'student.ts'
        return [sys.executable, '-u', '-m', 'scripts.deployment.export',
                '--checkpoint', str(checkpoint), '--config', str(directory / 'run_config.json'),
                '--output', str(directory / 'export' / filename), '--format', stage]
    if stage == 'benchmark':
        return [sys.executable, '-u', str(root / 'tools/benchmark_student.py'),
                '--checkpoint', str(checkpoint), '--device', 'cuda', '--warmup', '30',
                '--repeats', '200', '--threads', '4', '--with-macs',
                '--output', str(directory / 'export/benchmark.json')]
    raise ValueError(stage)


STAGE_FILES = {'evaluate': ['official_test_metrics.json', 'official_test_predictions.csv'],
               'state_dict': ['export/student_state.pth', 'export/student_state.pth.json'],
               'torchscript': ['export/student.ts', 'export/student.ts.json'],
               'benchmark': ['export/benchmark.json']}


def execute_command(command, directory, environment, stage, manifest):
    logs = directory / 'logs'
    logs.mkdir(exist_ok=True)
    attempt = sum(item['stage'] == stage for item in manifest['commands']) + 1
    log = logs / f'{stage}_{attempt:02d}.log'
    entry = {'stage': stage, 'command': command, 'started_at': now(),
             'log': log.relative_to(directory).as_posix()}
    manifest['commands'].append(entry)
    write_json(directory / 'run_manifest.json', manifest)
    environment = dict(os.environ, **environment)
    with log.open('x', encoding='utf-8') as handle:
        handle.write(shlex.join(command) + '\n')
        handle.flush()
        process = subprocess.Popen(command, cwd=Path(environment['POSTKD_STARNET_WEIGHTS']).parents[2], env=environment, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1)
        try:
            for line in process.stdout:
                handle.write(line)
                handle.flush()
                print(line, end='', flush=True)
            returncode = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    entry.update(finished_at=now(), returncode=returncode)
    write_json(directory / 'run_manifest.json', manifest)
    if returncode:
        raise RuntimeError(f'{stage} exited {returncode}; see {log}')


def validate_stage(run, stage):
    directory = Path(run['output_dir'])
    expected_sha = sha256(directory / 'best_model.pth')
    if stage == 'evaluate':
        result = read_json(directory / 'official_test_metrics.json')
        if result.get('checkpoint_sha256') != expected_sha or result.get('samples') != 3068 or result.get('tta'):
            raise ValueError('official test evidence has mismatched checkpoint, sample count, or inference protocol')
        from collect_rafdb_results import read_predictions
        measured, _ = read_predictions(directory / 'official_test_predictions.csv')
        if measured['samples'] != 3068:
            raise ValueError('official prediction count is not 3068')
        for key in ('accuracy', 'mean_class_acc', 'macro_f1'):
            if abs(float(measured[key]) - float(result['metrics'][key])) > 1e-5:
                raise ValueError('official metrics and per-image predictions differ')
    elif stage in ('state_dict', 'torchscript'):
        names = STAGE_FILES[stage]
        result = read_json(directory / names[1])
        if result.get('source_checkpoint_sha256') != expected_sha or result.get('export_sha256') != sha256(directory / names[0]):
            raise ValueError('student export provenance does not match checkpoint or output content')
    else:
        result = read_json(directory / STAGE_FILES[stage][0])
        recorded_sha = result.get('checkpoint_sha256', result.get('source_checkpoint_sha256'))
        if recorded_sha != expected_sha:
            raise ValueError('benchmark checkpoint SHA differs from selected checkpoint')


def run_one(run, mode, resume_existing, suite_hash):
    directory = Path(run['output_dir'])
    manifest_path = directory / 'run_manifest.json'
    if directory.exists() and any(directory.iterdir()):
        if not resume_existing or not manifest_path.is_file():
            raise FileExistsError(f'nonempty run requires a matching manifest and --resume-existing: {directory}')
        manifest = read_json(manifest_path)
        if manifest.get('plan_sha256') != run['plan_sha256'] or manifest.get('suite_sha256') != suite_hash:
            raise ValueError(f'run plan/content fingerprint changed: {directory}')
        verify_artifacts(directory, manifest.get('artifacts', {}))
    else:
        directory.mkdir(parents=True, exist_ok=True)
        manifest = {'schema': 'postkd.rafdb-run.v1', 'recipe': run['recipe'], 'variant': run['recipe'],
                    'seed': run['seed'], 'mode': mode, 'plan_sha256': run['plan_sha256'],
                    'suite_sha256': suite_hash, 'created_at': now(), 'status': 'planned',
                    'commands': [], 'artifacts': {}}
        write_json(manifest_path, manifest)
    try:
        trained = False
        config_path = directory / 'run_config.json'
        if config_path.is_file():
            problems = config_errors(run)
            if problems:
                raise ValueError('saved run configuration differs: ' + '; '.join(problems))
            restarted = restart_uncommitted_zero_epoch_run(run, manifest)
            if not restarted:
                status = checked_training_status(run, allow_incomplete=True)
                trained = status['status'] in ('completed', 'early_stopped')
        if not trained:
            command = list(run['command'])
            if config_path.is_file():
                command.extend(['--resume', str(directory / 'last_model.pth')])
            elif (directory / 'last_model.pth').exists() or (directory / 'best_model.pth').exists():
                raise ValueError('orphan checkpoint without run_config.json; preserve this run and use a new root')
            manifest['status'] = 'training'
            execute_command(command, directory, run['environment'], 'training', manifest)
            problems = config_errors(run)
            if problems:
                raise ValueError('trainer configuration differs from requested plan: ' + '; '.join(problems))
        checked_training_status(run)
        for filename in ('run_config.json', 'training_status.json', 'best_model.pth', 'last_model.pth'):
            manifest['artifacts'][filename] = sha256(directory / filename)
        for filename in ('data_split.json', 'best_metrics.json', 'training_history.json', 'epoch_metrics.csv'):
            if (directory / filename).is_file():
                manifest['artifacts'][filename] = sha256(directory / filename)
        write_json(manifest_path, manifest)
        stages = (['evaluate'] if mode == 'formal' else []) + ['state_dict', 'torchscript'] + (['benchmark'] if mode == 'formal' else [])
        for stage in stages:
            names = STAGE_FILES[stage]
            existing = [name for name in names if (directory / name).exists()]
            if existing and len(existing) != len(names):
                archive_uncommitted_stage(directory, stage, names, manifest, 'stage output set is incomplete')
                existing = []
            elif existing:
                try:
                    validate_stage(run, stage)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    archive_uncommitted_stage(directory, stage, names, manifest,
                                              f'output validation failed: {type(error).__name__}: {error}')
                    existing = []
            if not existing:
                manifest['status'] = stage
                execute_command(stage_command(run, stage), directory, run['environment'], stage, manifest)
            validate_stage(run, stage)
            for name in names:
                manifest['artifacts'][name] = sha256(directory / name)
            write_json(manifest_path, manifest)
        manifest.update(status='completed', completed_at=now())
        write_json(manifest_path, manifest)
    except BaseException as error:
        manifest.update(status='interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                        error=f'{type(error).__name__}: {error}', updated_at=now())
        write_json(manifest_path, manifest)
        raise


def acquire_lock(directory, clear_stale=False):
    lock = directory / '.suite.lock'
    if lock.exists() and clear_stale:
        saved = read_json(lock)
        if saved.get('host') == socket.gethostname():
            pid = int(saved.get('pid', 0))
            if pid > 0:
                if os.name == 'nt':
                    raise RuntimeError('clear a Windows lock only after manually checking its process; automatic stale-PID checks are supported on Linux')
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    pass
                except OSError as error:
                    raise RuntimeError('cannot establish that the old suite process exited') from error
                else:
                    raise RuntimeError(f'suite process {pid} is still running; refusing to clear its lock')
        lock.unlink()
    try:
        with lock.open('x', encoding='utf-8') as handle:
            json.dump({'pid': os.getpid(), 'host': socket.gethostname(), 'started_at': now()}, handle)
    except FileExistsError as error:
        raise RuntimeError('suite is locked; inspect .suite.lock, then use --clear-stale-lock only after the earlier job has stopped') from error
    return lock


def execute_plan(plan, args):
    root, directory = plan['root'], plan['experiment_root']
    # Check the strongest required assets once; GAP CE alone would not inspect
    # the teacher, whereas all current suites also contain a KD arm.
    full_preflight(next(run for run in plan['runs'] if run['options']['teacher_mode'] != 'none'))
    os.environ.update(plan['environment'])
    require_gpu()
    fingerprint = input_fingerprint(plan)
    expected = dict(plan['manifest'], input_sha256=fingerprint['sha256'])
    # This content contract is shared by core and its ablation extension. Each
    # individual recipe is additionally bound by its own plan hash below.
    suite_hash = object_hash({'input_sha256': fingerprint['sha256'],
                              'mode': plan['mode'], 'schema': SCHEMA})
    manifest_path = directory / 'suite_manifest.json'
    if directory.exists() and any(directory.iterdir()):
        if not args.resume_existing or not manifest_path.is_file():
            raise FileExistsError('existing experiment root requires matching suite_manifest.json and --resume-existing')
        saved = read_json(manifest_path)
        if saved.get('suite_sha256') != suite_hash:
            raise ValueError('suite configuration or input files changed; resume cannot mix experiments')
        requested_runs = {run['id']: run for run in expected['runs']}
        for previous in saved.get('runs', []):
            requested = requested_runs.get(previous['id'])
            if requested is None or requested['plan_sha256'] != previous['plan_sha256']:
                raise ValueError('resume may extend a suite, but cannot remove runs or change an existing recipe/batch/seed/budget')
    else:
        directory.mkdir(parents=True, exist_ok=True)
    lock = acquire_lock(directory, args.clear_stale_lock)
    try:
        if not manifest_path.is_file():
            write_json(manifest_path, dict(expected, suite_sha256=suite_hash, created_at=now()))
            write_json(directory / 'input_sha256_manifest.json', fingerprint)
        elif read_json(manifest_path)['runs'] != expected['runs']:
            previous = read_json(manifest_path)
            write_json(directory / 'manifest_history' / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.json'), previous)
            write_json(manifest_path, dict(expected, suite_sha256=suite_hash,
                                          created_at=previous['created_at'], extended_at=now()))
        import torch
        import torchvision
        import timm
        environment = {'recorded_at': now(), 'python': sys.version, 'platform': platform.platform(),
                       'torch': torch.__version__, 'torchvision': torchvision.__version__, 'timm': timm.__version__,
                       'cuda_runtime': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0),
                       'environment': plan['environment'], 'formal_cuda_validation': 'performed_by_this_execution'}
        attempts = directory / 'environment'
        write_json(attempts / (datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.json'), environment)
        write_json(directory / 'suite_status.json', {'status': 'running', 'mode': plan['mode'],
                   'runs': len(plan['runs']), 'updated_at': now(), 'suite_sha256': suite_hash})
        for run in plan['runs']:
            print(f"\n{run['id']} ({plan['mode']})", flush=True)
            run_one(run, plan['mode'], args.resume_existing, suite_hash)
        if plan['mode'] == 'formal':
            subprocess.run([sys.executable, str(root / 'tools/collect_rafdb_results.py'),
                            '--experiment-root', str(directory)], cwd=root, check=True)
        write_json(directory / 'suite_status.json', {'status': 'completed', 'mode': plan['mode'],
                   'runs': len(plan['runs']), 'completed_at': now(), 'suite_sha256': suite_hash,
                   'official_test_evaluated': plan['mode'] == 'formal'})
    except BaseException as error:
        write_json(directory / 'suite_status.json', {'status': 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                   'mode': plan['mode'], 'runs': len(plan['runs']), 'updated_at': now(),
                   'suite_sha256': suite_hash, 'error': f'{type(error).__name__}: {error}'})
        raise
    finally:
        lock.unlink(missing_ok=True)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    parser = make_parser()
    args = parser.parse_args(argv)
    try:
        plan = build_plan(args)
        problems = sorted({message for run in plan['runs'] for message in resource_errors(run)})
        preview = {'mode': plan['mode'], 'action': 'execute' if args.execute else 'preview',
                   'experiment_root': str(plan['experiment_root']), 'run_count': len(plan['runs']),
                   'effective_batch_size': args.batch_size * args.gradient_accumulation_steps,
                   'formal_test': plan['manifest']['official_test'], 'resource_problems': problems,
                   'runs': [{'id': run['id'], 'epochs': run['options']['epochs'],
                             'description': run['description'], 'command': shlex.join(run['command'])}
                            for run in plan['runs']]}
        print(json.dumps(preview, ensure_ascii=False, indent=2), flush=True)
        if not args.execute:
            print('Preview only: no training, experiment directory, or GPU allocation was started.')
            return 0
        if problems:
            raise ValueError('resolve the listed resource problems before execution')
        execute_plan(plan, args)
        return 0
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    raise SystemExit(main())
