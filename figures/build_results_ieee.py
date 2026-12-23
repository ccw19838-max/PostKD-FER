"""Redraw PostKD result figures from preserved CSV files, without new experiments.

Usage: python build_results_ieee.py --data-dir data --output-dir .
Dependencies: matplotlib>=3.10, numpy>=1.26, Pillow>=10.
All positions use full-precision CSV values. Seed SD uses ddof=1.
"""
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
from matplotlib.ticker import ScalarFormatter, NullLocator, MultipleLocator
import numpy as np
from PIL import Image

WIDTH_MM = 182.0
DPI = 600
COLORS = ['#7F7F7F', '#0072B2', '#E69F00', '#CC79A7', '#009E73']
MARKERS = ['o', 's', 'D', '^', 'v']
NAMES = ['GAP-CE', 'GAP-KD', 'GAP-DKD', 'MSC-final', 'MSC-full']
KEYS = ['gap_ce', 'gap_kd', 'gap_dkd', 'msc_final_kd', 'msc_full_kd']
CLASSES = ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral']
STYLE = dict(zip(NAMES, zip(COLORS, MARKERS)))

plt.rcParams.update({
    'font.family': PAPER_FONT, 'font.size': 10,
    'axes.labelsize': 10, 'axes.titlesize': 10, 'xtick.labelsize': 10,
    'ytick.labelsize': 10, 'legend.fontsize': 10,
    'axes.linewidth': .65, 'xtick.major.width': .65, 'ytick.major.width': .65,
    'lines.linewidth': .85, 'pdf.fonttype': 42, 'ps.fonttype': 42,
    'svg.fonttype': 'none', 'savefig.facecolor': 'white',
    'mathtext.fontset': 'custom', 'mathtext.rm': PAPER_FONT,
    'mathtext.it': PAPER_FONT+':italic', 'mathtext.bf': PAPER_FONT+':bold',
})


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def close(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-8, rel_tol=1e-9), (a,b)

def basic_axes(ax, axis='x'):
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    ax.grid(axis=axis, color='#E3E3E3', linewidth=.5, zorder=0)
    ax.set_axisbelow(True)

def canvas(height_mm):
    return plt.figure(figsize=(WIDTH_MM/25.4, height_mm/25.4), facecolor='white')

def save(fig, out, stem, height_mm, sources, caption, metadata):
    # Fixed canvas rather than bbox_inches='tight' preserves nominal physical size.
    fig.canvas.draw()
    for ext in ['pdf','svg','png']:
        kwargs = {'dpi': DPI} if ext=='png' else {}
        fig.savefig(out/f'{stem}.{ext}', **kwargs)
    im=Image.open(out/f'{stem}.png')
    metadata[stem] = {
        'width_mm': WIDTH_MM, 'height_mm': height_mm,
        'png_pixels': list(im.size), 'png_dpi': list(im.info.get('dpi', ())),
        'font': PAPER_FONT, 'font_size_pt': 10,
        'smallest_font_size_pt': 9.8 if stem=='figure4_confusion_comparison' else 10,
        'effective_font_pt_when_inserted_at_168mm': 10*168/182,
        'smallest_effective_font_pt_at_168mm': (9.8 if stem=='figure4_confusion_comparison' else 10)*168/182,
        'outputs': {ext: sha(out/f'{stem}.{ext}') for ext in ['png','pdf','svg']},
        'data_files': [{'path':p.name,'sha256':sha(p)} for p in sources],
        'caption_en': caption,
    }
    plt.close(fig)

def paired(data, out, metadata):
    path=data/'rafdb_paired_accuracy.csv'
    rows=read_csv(path)
    comparisons=['GAP-KD - GAP-CE','GAP-DKD - GAP-KD','MSC-final - GAP-KD','MSC-full - MSC-final']
    height=82.05844444444445*182/168
    fig=canvas(height)
    ax=fig.add_axes([.34,.21,.45,.63])
    seeds=[42,2026,3407]
    markers=['o','s','^']
    seed_colors=['#0072B2','#E69F00','#009E73']
    offsets=[.14,0,-.14]
    for j,comp in enumerate(comparisons):
        group=[r for r in rows if r['comparison']==comp]
        assert len(group)==3
        lookup={int(r['seed']):r for r in group}
        values=[float(lookup[s]['difference_percentage_points']) for s in seeds]
        mean=statistics.mean(values);sd=statistics.stdev(values)
        for r in group:
            close(mean,r['mean']);close(sd,r['sample_std_ddof1'])
        y=3-j
        for s,m,c,off in zip(seeds,markers,seed_colors,offsets):
            ax.plot(float(lookup[s]['difference_percentage_points']),y+off,m,
                    color=c,markersize=5.0,markeredgecolor='white',markeredgewidth=.4,zorder=3)
        ax.errorbar(mean,y,xerr=sd,fmt='D',markersize=5.3,color='black',
                    elinewidth=1,capsize=3.2,zorder=4)
        ax.text(1.05,y,f'{mean:+.2f} ± {sd:.2f}',transform=ax.get_yaxis_transform(),
                ha='left',va='center',clip_on=False)
    ax.set_yticks(range(4),[x.replace(' - ',' − ') for x in comparisons[::-1]])
    ax.tick_params(axis='y',length=0,pad=9)
    ax.set_ylim(-.5,3.5);ax.set_xlim(-1.65,3.2)
    ax.set_xticks([-1,0,1,2,3])
    ax.set_xlabel('Accuracy difference (percentage points)',labelpad=9)
    ax.axvline(0,color='#7D7D7D',linestyle='--',linewidth=.8,zorder=1)
    basic_axes(ax)
    ax.spines['left'].set_visible(False)
    handles=[Line2D([],[],color=c,marker=m,linestyle='none',markersize=5.0,label=f'Seed {s}')
             for s,m,c in zip(seeds,markers,seed_colors)]
    handles.append(Line2D([],[],color='black',marker='D',linestyle='-',markersize=5,label='Mean ± SD'))
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.52,.97),frameon=False,
               ncol=4,columnspacing=1.1,handlelength=1.2,handletextpad=.5)
    ax.text(1.05,1.035,'Mean ± SD',transform=ax.transAxes,ha='left',va='bottom')
    caption=('Seed-paired accuracy differences on RAF-DB. Circles, squares and triangles denote seeds '
             '42, 2026 and 3407; black diamonds and horizontal error bars denote the mean and sample '
             'standard deviation (ddof=1) of the three paired differences. Positive values favor the '
             'first configuration. The vertical dashed line denotes zero difference.')
    save(fig,out,'figure3_paired_accuracy',height,[path],caption,metadata)

def label_ink(value,mesh):
    # Contrast is measured after rounding the background to the exported 8-bit RGB.
    srgb = np.rint(np.array(mesh.cmap(mesh.norm(float(value)))[:3])*255)/255.
    rgb = np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
    lum = rgb @ np.array([.2126,.7152,.0722])
    black = (lum+.05)/.05
    white = 1.05/(lum+.05)
    assert max(black,white)>=4.5
    return 'white' if white>black else 'black'


def confusion(data,out,metadata):
    path=data/'rafdb_confusion_values.csv'; cp=data/'rafdb_class_counts.csv'
    rows=read_csv(path); counts=read_csv(cp)
    height=144.46377777777778*182/168
    fig=canvas(height)
    # 2x2 is intentionally retained to match the existing, unchanged manuscript caption.
    x1,x2=.16,.62; w=.28; h=w*WIDTH_MM/height
    top,bottom=.61,.16
    axbar=fig.add_axes([x1,top,w,h])
    values=[int(r['student_train_count']) for r in counts]
    assert sum(values)==10429
    axbar.barh(np.arange(7),values,color='#8B8B8B',height=.64,zorder=2)
    axbar.set_yticks(np.arange(7),CLASSES)
    axbar.invert_yaxis();axbar.set_xlim(0,4800)
    axbar.set_xticks([0,2000,4000]);axbar.set_xlabel('Number of images',labelpad=5)
    axbar.tick_params(axis='y',length=0,pad=3)
    for j,v in enumerate(values):
        axbar.text(v+85,j,f'{v:,}',va='center',ha='left')
    axbar.set_title('(a) Student training split',loc='left',pad=9)
    basic_axes(axbar)
    for side in ['left','right','top']:axbar.spines[side].set_visible(False)
    positions=[(x2,top),(x1,bottom),(x2,bottom)]
    variants=['gap_ce','gap_kd','msc_final_kd']
    labels=['(b) GAP-CE','(c) GAP-KD','(d) MSC-final']
    meshes=[]
    for variant,label,(x,y) in zip(variants,labels,positions):
        ax=fig.add_axes([x,y,w,h])
        matrix=np.zeros((7,7)); seen=set()
        for r in rows:
            if r['variant']==variant:
                ij=(int(r['true_index']),int(r['predicted_index']))
                assert ij not in seen
                seen.add(ij);matrix[ij]=float(r['mean_percent'])
        assert len(seen)==49
        assert np.allclose(matrix.sum(axis=1),100,atol=1e-8)
        mesh=ax.pcolormesh(np.arange(8),np.arange(8),matrix,cmap='Blues',vmin=0,vmax=100,
                          edgecolors='white',linewidth=.25,rasterized=False)
        meshes.append(mesh)
        ax.set_xlim(0,7);ax.set_ylim(7,0);ax.set_aspect('equal')
        # Full class names remain on every y-axis; matching x-axis abbreviations
        # preserve 10 pt text and prevent panel overlap at final print size.
        ax.set_xticks(np.arange(7)+.5,['Sur','Fea','Dis','Hap','Sad','Ang','Neu'])
        ax.set_yticks(np.arange(7)+.5,CLASSES)
        ax.tick_params(length=0,pad=3)
        ax.set_xlabel('Predicted class',labelpad=3)
        ax.set_ylabel('True class',labelpad=5)
        ax.set_title(label,loc='left',pad=9)
        for i in range(7):
            for j in range(7):
                ax.text(j+.5,i+.5,f'{matrix[i,j]:.1f}',ha='center',va='center',
                        color=label_ink(matrix[i,j],mesh),fontsize=9.8)
        for spine in ax.spines.values():spine.set_visible(False)
    cax=fig.add_axes([.928,.19,.014,.69])
    cb=fig.colorbar(meshes[0],cax=cax,ticks=[0,20,40,60,80,100])
    cb.solids.set_rasterized(False)
    cb.outline.set_linewidth(.5)
    cb.ax.tick_params(labelsize=10,length=2,pad=2)
    cb.ax.set_title('%',pad=6)
    caption=('Class counts in the fixed student training split (a), and RAF-DB test confusion matrices '
             '(b–d). For each configuration, each seed is evaluated on the same 3,068 test images; '
             'confusion matrices are normalized by true-class row before averaging across three seeds. '
             'Rows denote true classes and columns predicted classes. Values are percentages.')
    save(fig,out,'figure4_confusion_comparison',height,[path,cp],caption,metadata)

def size_accuracy(data,out,metadata):
    path=data/'rafdb_accuracy_size.csv'; rows=read_csv(path)
    height=96.96980555555555*182/168
    fig=canvas(height)
    axs=[fig.add_axes([.095,.27,.365,.61]),fig.add_axes([.595,.27,.365,.61])]
    for ax in axs:
        basic_axes(ax,axis='both');ax.set_xlabel('Parameters (M)',labelpad=7)
        ax.set_ylabel('Accuracy (%)',labelpad=5)
    axs[0].set_xscale('log');axs[0].set_xlim(.95,65);axs[0].set_ylim(85.8,93.3)
    axs[0].set_xticks([1,2,5,10,50]);axs[0].xaxis.set_major_formatter(ScalarFormatter())
    axs[0].xaxis.set_minor_locator(NullLocator())
    axs[0].set_title('(a) Literature context',loc='left',pad=10)
    axs[1].set_xlim(2.65,2.86);axs[1].set_ylim(86.0,90.2)
    axs[1].set_xticks([2.677135,2.816104],['2.677','2.816'])
    axs[1].yaxis.set_major_locator(MultipleLocator(1))
    axs[1].set_title('(b) Student configurations',loc='left',pad=10)
    for r in rows:
        x=float(r['parameters_M']);y=float(r['accuracy_mean'])
        if r['source_type']=='current_experiment':
            color,marker=STYLE[r['name']]
            for ax in axs:
                ax.errorbar(x,y,yerr=float(r['accuracy_sample_std']),fmt=marker,color=color,
                            markersize=6,capsize=3,elinewidth=.9,markeredgecolor='#333333',
                            markeredgewidth=.45,zorder=4)
        else:
            marker='o'
            axs[0].plot(x,y,marker,markersize=7.5,markerfacecolor='white',
                        markeredgecolor='black',markeredgewidth=.85,zorder=3)
            text=r['name'].split(' [')[0]+'\n(reported)'
            if r['name'].startswith('POSTER'):
                axs[0].annotate(text,(x,y),xytext=(-10,-17),textcoords='offset points',
                                ha='right',va='top',
                                arrowprops=dict(arrowstyle='-',color='#5A5A5A',linewidth=.55,
                                                shrinkA=3,shrinkB=5))
            else:
                axs[0].annotate(text,(x,y),xytext=(4.2,87.55),textcoords='data',
                                ha='left',va='top',
                                arrowprops=dict(arrowstyle='-',color='#5A5A5A',linewidth=.55,
                                                shrinkA=3,shrinkB=5,
                                                connectionstyle='angle,angleA=0,angleB=-90,rad=0'))
    label_pos={
        'GAP-CE':(2.692,86.25,'left'),
        'GAP-KD':(2.694,88.98,'left'),
        'GAP-DKD':(2.691,89.78,'left'),
        'MSC-final':(2.803,89.20,'right'),
        'MSC-full':(2.803,87.55,'right'),
    }
    for r in rows:
        if r['source_type']=='current_experiment':
            x,y,ha=label_pos[r['name']]
            axs[1].annotate(r['name'],(float(r['parameters_M']),float(r['accuracy_mean'])),
                            xytext=(x,y),textcoords='data',ha=ha,va='center',
                            arrowprops=dict(arrowstyle='-',color='#5A5A5A',linewidth=.55,
                                            shrinkA=3,shrinkB=5))
    handles=[Line2D([],[],marker=m,color=c,linestyle='none',markersize=5.5,
                    markeredgecolor='#333333',markeredgewidth=.45,label=n)
             for n,c,m in zip(NAMES,COLORS,MARKERS)]
    handles.append(Line2D([],[],marker='o',color='black',markerfacecolor='white',
                          linestyle='none',markersize=6,label='Literature report'))
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.52,.035),ncol=3,
               frameon=False,columnspacing=1.2,handletextpad=.55)
    caption=('Accuracy versus parameter count. Filled points denote current experiments (mean ± '
             'sample standard deviation across three seeds); hollow points are literature-reported '
             'values for EfficientFace and POSTER++, obtained under different training protocols. '
             '(a) Literature context on a logarithmic parameter axis. (b) Linear-axis enlargement '
             'of the five student configurations. No horizontal jitter is applied.')
    save(fig,out,'figure5_accuracy_size',height,[path],caption,metadata)

def main():
    parser=argparse.ArgumentParser()
    base=Path(__file__).resolve().parent
    parser.add_argument('--data-dir',type=Path,default=base.parent/'reference')
    parser.add_argument('--output-dir',type=Path,default=base.parent/'outputs/figures')
    args=parser.parse_args();args.output_dir.mkdir(parents=True,exist_ok=True)
    metadata={}
    for builder in [paired,confusion,size_accuracy]:builder(args.data_dir,args.output_dir,metadata)
    (args.output_dir/'result_figures_ieee_manifest.json').write_text(
        json.dumps({'matplotlib':matplotlib.__version__,'numpy':np.__version__,
                    'description':'All statistical plots read actual preserved CSV values; no retraining.',
                    'figures':metadata},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (args.output_dir/'result_figure_captions_en.txt').write_text(
        '\n\n'.join(k+'\n'+v['caption_en'] for k,v in metadata.items())+'\n',encoding='utf-8')
    print(json.dumps({k:v['png_pixels'] for k,v in metadata.items()},indent=2))

if __name__=='__main__':main()
