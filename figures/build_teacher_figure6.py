"""Draw the teacher and student FERPlus comparison from aggregate metrics."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
PAPER_FONT = 'Arial' if any(f.name == 'Arial' for f in fm.fontManager.ttflist) else 'DejaVu Sans'
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from PIL import Image

BASE=Path(__file__).resolve().parent
WIDTH_MM=182.0
HEIGHT_MM=100.0
STEM='figure6_ferplus_teacher_student'
KEYS=['gap_ce','gap_kd','gap_dkd','msc_final_kd','msc_full_kd']
NAMES=['GAP-CE','GAP-KD','GAP-DKD','MSC-final','MSC-full']
COLORS=['#7F7F7F','#0072B2','#E69F00','#CC79A7','#009E73']
MARKERS=['o','s','D','^','v']
METRICS=['accuracy','mean_class_accuracy','macro_f1']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def close(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-9,abs_tol=1e-8),(a,b)
def write_json(p,obj):
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--teacher-metrics',type=Path,default=BASE.parent/'reference/teacher_metrics.json')
    p.add_argument('--student-runs',type=Path,default=BASE.parent/'reference/ferplus_run_metrics.csv')
    p.add_argument('--student-groups',type=Path,default=BASE.parent/'reference/ferplus_group_metrics.csv')
    p.add_argument('--output-dir',type=Path,default=BASE.parent/'outputs/figures')
    args=p.parse_args()
    teacher=json.loads(args.teacher_metrics.read_text(encoding='utf-8-sig'))
    if teacher['status'] not in ('completed','complete'):
        raise ValueError('Teacher evaluation is not marked completed; refusing to draw.')
    if not all(k in teacher for k in METRICS):
        raise ValueError('Teacher result lacks required canonical metrics.')
    if teacher.get('teacher_checkpoints')!=1 or teacher.get('training_seed_std') is not None:
        raise ValueError('Expected one teacher checkpoint with no training-seed SD.')
    if teacher.get('training_performed') is not False or teacher.get('target_domain_adaptation') is not False:
        raise ValueError('Expected evaluation-only result without target adaptation.')
    sample_count=teacher.get('samples',teacher.get('sample_count',teacher.get('num_samples')))
    if sample_count is None and 'confusion_matrix' in teacher:
        sample_count=sum(map(sum,teacher['confusion_matrix']))
    if sample_count!=3137:raise ValueError(f'Wrong teacher test sample count: {sample_count}')
    for metric in METRICS:
        if not math.isfinite(float(teacher[metric])) or not 0<=float(teacher[metric])<=100:
            raise ValueError(f'Invalid teacher {metric}')
    runs=rows(args.student_runs)
    groups={r['variant']:r for r in rows(args.student_groups)}
    assert len(runs)==15 and set(groups)==set(KEYS)
    plotted={}
    for key in KEYS:
        subset=sorted([r for r in runs if r['variant']==key],key=lambda x:[42,2026,3407].index(int(x['seed'])))
        assert len(subset)==3 and {int(r['seed']) for r in subset}=={42,2026,3407}
        assert all(int(r['samples'])==3137 for r in subset)
        plotted[key]={}
        for metric in METRICS:
            values=[float(r[metric]) for r in subset]
            mean=statistics.mean(values);sd=statistics.stdev(values)
            close(mean,groups[key][metric+'_mean']);close(sd,groups[key][metric+'_std'])
            plotted[key][metric]={'seeds':[42,2026,3407],'values':values,'mean':mean,'sample_sd':sd}
    plt.rcParams.update({'font.family':PAPER_FONT,'font.size':10,
        'axes.labelsize':10,'axes.titlesize':10,'xtick.labelsize':10,'ytick.labelsize':10,
        'legend.fontsize':10,'axes.linewidth':.65,'xtick.major.width':.65,
        'ytick.major.width':.65,'lines.linewidth':.85,'pdf.fonttype':42,'ps.fonttype':42,
        'svg.fonttype':'none','savefig.facecolor':'white'})
    
    fig=plt.figure(figsize=(WIDTH_MM/25.4,HEIGHT_MM/25.4),facecolor='white')
    titles=['(a) Accuracy','(b) Mean class accuracy','(c) Macro-F1']
    axes_limits={}
    for j,(metric,title) in enumerate(zip(METRICS,titles)):
        ax=fig.add_axes([.18+j*.267,.23,.235,.65])
        teacher_value=float(teacher[metric])
        ax.plot(teacher_value,5,marker='h',markersize=7.3,
                markerfacecolor='white',markeredgecolor='black',markeredgewidth=1.05,
                linestyle='none',zorder=5)
        values_for_limits=[teacher_value]
        for i,(key,color,marker) in enumerate(zip(KEYS,COLORS,MARKERS)):
            d=plotted[key][metric];y=4-i
            mean,sd=d['mean'],d['sample_sd']
            values_for_limits.extend(d['values']+[mean-sd,mean+sd])
            ax.errorbar(mean,y,xerr=sd,fmt=marker,markersize=6,color=color,
                        capsize=3,elinewidth=.9,markeredgecolor='#333333',markeredgewidth=.4,zorder=4)
            for value,off in zip(d['values'],[.15,0,-.15]):
                ax.plot(value,y+off,'o',markersize=2.7,color=color,alpha=.8,zorder=3)
        low,high=min(values_for_limits),max(values_for_limits)
        pad=max(.45,(high-low)*.09)
        limits=(max(0,low-pad),min(100,high+pad))
        axes_limits[metric]=list(limits)
        ax.set_xlim(*limits);ax.set_ylim(-.5,5.5)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4,min_n_ticks=3,steps=[1,2,2.5,5,10]))
        ax.set_yticks(range(6),(NAMES[::-1]+['POSTER++\nteacher']) if j==0 else ['']*6)
        ax.tick_params(axis='y',length=0,pad=7)
        ax.set_xlabel('Score (%)',labelpad=7)
        ax.set_title(title,loc='left',pad=10,fontsize=10)
        for side in ['top','right','left']:ax.spines[side].set_visible(False)
        ax.grid(axis='x',color='#E3E3E3',linewidth=.5,zorder=0)
        ax.set_axisbelow(True)
        # Separate one teacher checkpoint from the three-seed student groups.
        ax.axhline(4.5,color='#BDBDBD',linewidth=.55,linestyle=(0,(2,3)),zorder=1)
    handles=[
        Line2D([],[],marker='h',markerfacecolor='white',markeredgecolor='black',
               markeredgewidth=1.05,color='black',linestyle='none',markersize=6.5,label='Teacher checkpoint'),
        Line2D([],[],marker='o',color='#777777',linestyle='none',markersize=3,label='Student seed'),
        Line2D([],[],marker='D',color='black',linestyle='-',markersize=5,label='Student mean ± SD'),
    ]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.525,.035),ncol=3,
               frameon=False,columnspacing=.9,handletextpad=.45)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for ext in ['png','pdf','svg']:
        fig.savefig(args.output_dir/f'{STEM}.{ext}',dpi=600 if ext=='png' else None)
    fig.canvas.draw()
    caption=('Zero-retraining evaluation on the same 3,137-image common-seven-class FERPlus '
             'PrivateTest subset. The hollow hexagon denotes the single RAF-DB POSTER++ teacher '
             'checkpoint used for distillation; it has no across-training-seed standard deviation. '
             'Each student configuration retains its three source-training seeds (42, 2026 and '
             '3407). Small points denote individual student seeds; large filled markers and '
             'horizontal error bars denote student means and sample standard deviations (ddof=1). '
             'No target-domain fine-tuning, model selection or preprocessing tuning is performed.')
    with Image.open(args.output_dir/f'{STEM}.png') as im:
        dimensions=list(im.size);dpi=list(im.info.get('dpi',[]))
    metadata={'width_mm':WIDTH_MM,'height_mm':HEIGHT_MM,
              'word_width_mm':168,'word_height_mm':HEIGHT_MM*168/WIDTH_MM,
              'font':PAPER_FONT,'font_size_pt':10,'effective_font_pt_at_168mm':10*168/WIDTH_MM,
              'png_dimensions_px':dimensions,'png_dpi':dpi,'student_sd_ddof':1,
              'teacher_checkpoint_count':1,'teacher_sd':None,'sample_count':3137,
              'teacher_metrics':{m:float(teacher[m]) for m in METRICS},
              'student_plot_values':plotted,'axes_limits':axes_limits,'caption_en':caption,
              'input_files':[{'path':src.name,'sha256':sha(src)} for src in
                             (args.teacher_metrics, args.student_runs, args.student_groups)],
              'output_sha256':{ext:sha(args.output_dir/f'{STEM}.{ext}') for ext in ['png','pdf','svg']}}
    write_json(args.output_dir/'figure6_teacher_student_manifest.json',metadata)
    (args.output_dir/'figure6_caption_en.txt').write_text(caption+'\n',encoding='utf-8')
    plt.close(fig)
    print(json.dumps({'outputs':str(args.output_dir),'metrics':metadata['teacher_metrics'],
                      'width_mm':WIDTH_MM,'height_mm':HEIGHT_MM,'png_dimensions_px':dimensions},indent=2))

if __name__=='__main__':main()
