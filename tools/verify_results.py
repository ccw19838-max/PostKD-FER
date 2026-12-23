"""Recompute the reported classification results from aggregate integer counts."""
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'reference'
NAMES = dict(gap_ce='GAP-CE', gap_kd='GAP-KD', gap_dkd='GAP-DKD',
             msc_final_kd='MSC-final', msc_full_kd='MSC-full')
SEEDS = (42, 2026, 3407)
METRICS = ('accuracy', 'mean_class_accuracy', 'macro_f1')
CLASSES = ('Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral')
FER_SUPPORT = (396, 83, 18, 893, 384, 273, 1090)


def table(name):
    with (REF / (name + '.csv')).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def obj(name):
    return json.loads((REF / (name + '.json')).read_text(encoding='utf-8'))


def check(observed, expected):
    if not math.isclose(float(observed), float(expected), abs_tol=1e-7, rel_tol=1e-10):
        raise ValueError(f'Mismatch: {observed} vs {expected}')


def scores(cm):
    """Compute sample accuracy, macro recall and macro F1, all in percent."""
    if len(cm) != 7 or any(len(row) != 7 or any(type(n) is not int or n < 0 for n in row)
                           for row in cm):
        raise ValueError('Expected a 7-by-7 matrix of nonnegative integer counts')
    support = list(map(sum, cm))
    if not min(support):
        raise ValueError('Every class needs at least one example')
    correct = [cm[i][i] for i in range(7)]
    recalls = [100 * n / support[i] for i, n in enumerate(correct)]
    f1 = [200 * correct[i] / (support[i] + sum(row[i] for row in cm)) for i in range(7)]
    return dict(samples=sum(support), correct=sum(correct),
                accuracy=100 * sum(correct) / sum(support),
                mean_class_accuracy=mean(recalls), macro_f1=mean(f1), recall=recalls)


def main():
    matrices = obj('confusion_counts')
    if len(matrices) != 31:
        raise ValueError('Expected 30 student runs and one teacher evaluation')
    cfg = json.loads((ROOT / 'configs/rafdb_experiments.json').read_text(encoding='utf-8'))
    if set(cfg['recipes']) != set(NAMES) or tuple(cfg['seeds']) != SEEDS:
        raise ValueError('Unexpected recipes or seeds')
    print('Table 1. CE, final distillation, branch distillation')
    for variant, label in NAMES.items():
        op = cfg['common'] | cfg['recipes'][variant]['overrides']
        w = [op[k] for k in ('hard_label_weight', 'logit_kd_weight', 'branch_kd_weight')]
        check(sum(w), 1)
        print(label, *w)
    counts = table('rafdb_class_counts')
    check(sum(int(r['student_train_count']) for r in counts), 10429)
    raf_support = tuple(int(r['test_count_per_seed']) for r in counts)
    check(sum(raf_support), 3068)
    values = {}
    for key, cm in matrices.items():
        dataset, rid = key.split('/')
        if tuple(map(sum, cm)) != (raf_support if dataset == 'rafdb' else FER_SUPPORT):
            raise ValueError('Unexpected class support in ' + key)
        values[dataset, rid] = scores(cm)
    for ds in ('rafdb', 'ferplus'):
        runs = table(ds + '_run_metrics')
        check(len(runs), 15)
        indexed = {(r['variant'], int(r['seed'])): r for r in runs}
        print('\n' + ds.upper() + '    Accuracy, MCA, Macro-F1 (%)     mean +/- sample SD')
        for variant, label in NAMES.items():
            rows = []
            for seed in SEEDS:
                line = indexed[variant, seed]
                x = values[ds, f'{variant}_seed{seed}']
                for k in METRICS + ('samples',):
                    check(x[k], line['mean_class_acc' if k == METRICS[1] and ds == 'rafdb' else k])
                if ds == 'ferplus':
                    check(x['correct'], line['correct'])
                rows.append(x)
            summary = []
            for k in METRICS:
                series = [x[k] for x in rows]
                a, b = mean(series), stdev(series)
                if ds == 'ferplus':
                    grp = next(r for r in table('ferplus_group_metrics') if r['variant'] == variant)
                    check(a, grp[k + '_mean'])
                    check(b, grp[k + '_std'])
                elif k == 'accuracy':
                    grp = next(r for r in table('rafdb_accuracy_size') if r['name'] == label)
                    check(a, grp['accuracy_mean'])
                    check(b, grp['accuracy_sample_std'])
                summary.append(f'{a:.2f} +/- {b:.2f}')
            print(f'{label:11}', '    '.join(summary))
            if ds == 'rafdb':
                print('  Recall (%)', *[f"{mean(x['recall'][i] for x in rows):.2f}" for i in range(7)])
    teacher = values['ferplus', 'teacher']
    for k in METRICS + ('samples', 'correct'):
        check(teacher[k], obj('teacher_metrics')[k])
    print('Teacher    ', '             '.join(f'{teacher[k]:.2f}' for k in METRICS))
    labels = {v: k for k, v in NAMES.items()}
    for ds, name in [('rafdb', 'rafdb_paired_accuracy'), ('ferplus', 'ferplus_paired_differences')]:
        for r in table(name):
            a, b = [labels.get(v, v) for v in r['comparison'].split(' - ')]
            k = r.get('metric', 'accuracy')
            diff = {s: values[ds, f'{a}_seed{s}'][k] - values[ds, f'{b}_seed{s}'][k] for s in SEEDS}
            check(mean(diff.values()), r['mean'])
            check(stdev(diff.values()), r['sample_std_ddof1'])
            if ds == 'rafdb':
                check(diff[int(r['seed'])], r['difference_percentage_points'])
            else:
                for s in SEEDS:
                    check(diff[s], r[f'seed{s}'])
    for r in table('rafdb_confusion_values'):
        i, j, v = int(r['true_index']), int(r['predicted_index']), r['variant']
        check(raf_support[i], r['test_support_per_seed'])
        check(mean(100 * matrices[f'rafdb/{v}_seed{s}'][i][j] / raf_support[i] for s in SEEDS),
              r['mean_percent'])
    print('\nReported student footprint. Parameters, MACs, TorchScript MiB')
    footprint = table('student_footprint')
    check(len(footprint), 15)
    for v, name in NAMES.items():
        rows = [r for r in footprint if r['variant'] == v]
        ref = next(r for r in table('rafdb_accuracy_size') if r['name'] == name)
        for x in rows:
            check(x['parameters'], float(ref['parameters_M']) * 1e6)
            check(x['macs'], float(ref['macs_G']) * 1e9)
        print(name, rows[0]['parameters'], rows[0]['macs'],
              f"{mean(int(r['torchscript_bytes']) for r in rows) / 2**20:.2f}")
    print('OK. Recomputed metrics from 31 aggregate matrices. No training or inference performed.')


if __name__ == '__main__':
    main()
