"""Code-derived PostKD diagrams. No training or synthetic experimental results.
Run with Python 3 and matplotlib, e.g. python build_structure_ieee.py.
"""
from pathlib import Path
import json
import argparse
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
PAPER_FONT = 'Arial' if any(f.name == 'Arial' for f in fm.fontManager.ttflist) else 'DejaVu Sans'
from matplotlib.patches import Rectangle, FancyArrowPatch, PathPatch
from matplotlib.path import Path as MPath
from matplotlib import patheffects

BASE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data-dir',type=Path,default=BASE.parent/'reference')
parser.add_argument('--output-dir',type=Path,default=BASE.parent/'outputs/figures')
ARGS=parser.parse_args()
ROOT=ARGS.output_dir.resolve()
ROOT.mkdir(parents=True,exist_ok=True)
SPEC_PATH=ARGS.data_dir/'architecture_spec.json'
SPEC=json.loads(SPEC_PATH.read_text(encoding='utf-8'))
plt.rcParams.update({'font.family':PAPER_FONT,'font.size':10,'pdf.fonttype':42,
                     'ps.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans',
                     'axes.unicode_minus':False})
BLACK='#222222';BLUE='#0072B2';GREEN='#008566';ORANGE='#C56B00';GRAY='#6B6B6B'

def canvas(h):
    fig=plt.figure(figsize=(182/25.4,h/25.4),facecolor='white')
    ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,182),ylim=(0,h));ax.axis('off')
    return fig,ax

def label(ax,x,y,s,size=10,ha='center',color=BLACK,weight='normal',**kwargs):
    return ax.text(x,y,s,ha=ha,va='center',fontsize=size,color=color,fontweight=weight,
                   linespacing=1.18,**kwargs)

def box(ax,x,y,w,h,s,edge=BLACK,face='white',size=10):
    ax.add_patch(Rectangle((x,y),w,h,linewidth=.75,edgecolor=edge,facecolor=face,zorder=3))
    label(ax,x+w/2,y+h/2,s,size=size)

def line(ax,pts,color=BLACK,dashed=False,arrow=True,lw=.85,zorder=2):
    path=MPath(pts,[MPath.MOVETO]+[MPath.LINETO]*(len(pts)-1))
    patch=FancyArrowPatch(path=path,arrowstyle='-|>' if arrow else '-',
                         mutation_scale=7,linewidth=lw,color=color,
                         linestyle=(0,(3,2)) if dashed else '-',zorder=zorder)
    ax.add_patch(patch)
    return patch

def dot(ax,x,y,color=BLACK):
    ax.plot(x,y,'o',color=color,markersize=2.0,zorder=5)

def save(fig,name):
    for ext in ['pdf','svg','png']:
        fig.savefig(ROOT/f'{name}.{ext}',dpi=600,facecolor='white',metadata={'Creator':'Matplotlib; PostKD source/configuration-derived diagram'})
    fig.savefig(ROOT/f'{name}_preview.png',dpi=150,facecolor='white')
    plt.close(fig)

def fig1():
    h=77.43711111111111*182/168
    fig,ax=canvas(h)
    label(ax,2,h-3.5,'(a) Training: GAP-KD',ha='left',weight='bold')
    box(ax,3,50,26,16,'Shared images\n224 × 224 × 3',size=10)
    label(ax,16,46.7,'Augmented / mixed',size=9.8)
    box(ax,40,63,42,13,'POSTER++ teacher\nFrozen · eval · no_grad',BLUE,'#EFF7FC')
    box(ax,40,37,42,13,'StarNet-S1 student\nGAP classifier',GREEN,'#EFF9F5')
    line(ax,[(29,58),(34,58),(34,69.8),(40,69.8)])
    line(ax,[(34,58),(34,43.5),(40,43.5)])
    dot(ax,34,58)
    label(ax,90,71.8,r'$z_t$')
    label(ax,90,46,r'$z_s$')
    line(ax,[(82,69.8),(106,69.8),(106,65),(109,65)])
    line(ax,[(82,43.5),(101,43.5),(101,59),(109,59)])
    line(ax,[(101,43.5),(115,43.5)])
    dot(ax,101,43.5)
    box(ax,109,54,37,20,r'$L_{\mathrm{KD}}=T^2\,\mathrm{KL}(p_t\Vert p_s)$'+'\n'+r'$p_k=\mathrm{softmax}(z_k/T)$'+'\n'+r'$k\in\{t,s\},\ T=4$',ORANGE,'#FFF8EF',9.8)
    box(ax,115,37.5,27,11.5,r'$L_{\mathrm{CE}}$',ORANGE,'#FFF8EF')
    box(ax,87,25,24,9,'Mixed labels',size=9.8)
    line(ax,[(111,29.8),(128.5,29.8),(128.5,37.5)])
    box(ax,150,44,29,17,'Total loss\n'+r'$0.4L_{\mathrm{CE}}$'+'\n'+r'$+\;0.6L_{\mathrm{KD}}$',ORANGE,'#FFF8EF',10)
    line(ax,[(146,64),(148,64),(148,57),(150,57)],ORANGE)
    line(ax,[(142,43.25),(146,43.25),(146,49),(150,49)],ORANGE)
    line(ax,[(164.5,44),(164.5,22),(61,22),(61,37)],GREEN,True,lw=.9)
    label(ax,110,18.5,'Student gradients',9.8,color=GREEN)
    line(ax,[(4,29),(14,29)],BLACK,lw=.8)
    label(ax,16,29,'Forward',size=9.8,ha='left')
    label(ax,2,16.5,'(b) Inference',ha='left',weight='bold')
    boxes=[(3,31,'Cropped face\n+ preprocessing'),(43,35,'StarNet-S1'),(87,30,'GAP classifier'),
           (126,24,'7-class logits'),(159,20,'Prediction')]
    for x,w,t in boxes:box(ax,x,2,w,10,t,edge=GREEN if x in [43,87] else BLACK,face='#EFF9F5' if x in [43,87] else 'white',size=9.8)
    for (x,w,_),(nx,_,_) in zip(boxes,boxes[1:]):line(ax,[(x+w,7),(nx,7)])
    save(fig,'fig1_training_inference')
    return {'width_mm':182,'height_mm':h,'font_pt_min':9.8,'font_pt_main':10}

def fig2():
    h=110.27522222222223*182/168
    fig,ax=canvas(h)
    label(ax,3,h-3.5,'(a) GAP',ha='left',weight='bold')
    label(ax,43,h-3.5,'(b) MSC · 2,816,104 total parameters',ha='left',weight='bold')
    # GAP is deliberately a single path.
    box(ax,3,97,31,13,r'$F_3$'+'\n192 × 7 × 7')
    box(ax,3,79,31,11,'Global average\npooling')
    box(ax,3,62,31,11,'Dropout (0.3)')
    box(ax,3,45,31,11,'Linear (192, 7)')
    label(ax,18.5,36,r'$z$')
    for top,bot in [(97,90),(79,73),(62,56),(45,39)]:line(ax,[(18.5,top),(18.5,bot)])
    label(ax,18.5,29.5,'Head: 1,351\nTotal: 2,677,135',size=9.8)
    # Three independent projections. Shared notation never means shared weights.
    xs=[43,89,135]; centers=[x+20 for x in xs]
    for i,(x,c,ci,hw) in enumerate(zip(xs,centers,[48,96,192],[28,14,7]),1):
        label(ax,c,106.5,rf'$F_{i}$'+f': {ci} × {hw} × {hw}',9.8)
        box(ax,x,77,40,24,'Concat(GAP, GMP)\n'+f'Linear ({2*ci}, 128)'+'\nLayerNorm · GELU\nDropout (0.3)',edge=GREEN,face='#EFF9F5',size=9.8)
        line(ax,[(c,103),(c,101)])
        line(ax,[(c,77),(c,73.5)])
        label(ax,c,71,rf'$h_{i}$'+': 128-d',9.8)
        line(ax,[(c,68),(c,65)])
        box(ax,x+4,56,32,9,'Linear (128, 7)',size=9.8)
        line(ax,[(c,56),(c,52.8)])
        label(ax,c,50.5,rf'$z_{i}$',size=10)
    label(ax,109,111.8,'Independent projections · 140,320 head parameters',size=9.8)
    # h routes to fusion: each route is a distinct tensor connection.
    for c,side,target in zip(centers,[41,87,133],[59,91,123]):
        line(ax,[(c,75),(side,75),(side,40),(target,40),(target,37)])
        dot(ax,c,75)
    # Branch-logit bus; crossing h routes has a white bridge, not a junction.
    for c in centers:line(ax,[(c,48),(c,44)],arrow=False)
    branch=line(ax,[(63,44),(163,44),(163,38)],arrow=True)
    branch.set_path_effects([patheffects.Stroke(linewidth=3.4,foreground='white'),patheffects.Normal()])
    for c in centers:dot(ax,c,44)
    box(ax,142,26,37,12,r'$\sum_i\mathrm{softmax}(a)_i z_i$',size=10)
    # Fusion block. h_i are concatenated, never summed.
    box(ax,43,20,94,17,r'$[h_1;h_2;h_3]$: 384 → Linear (384, 128)'+'\nLayerNorm · GELU · Dropout (0.3)\n'+r'Linear (128, 7) → $z_f$',edge=GREEN,face='#EFF9F5',size=9.8)
    line(ax,[(90,20),(90,17)])
    line(ax,[(160.5,26),(160.5,17)])
    box(ax,43,3,136,14,r'$z=(1-\sigma(b))z_f+\sigma(b)\sum_i\mathrm{softmax}(a)_i z_i$'+'\n'+r'Global $a\in\mathbb{R}^3$, $b\in\mathbb{R}$; initialized to zero',size=10)
    # Training-only supervision ports. The caption gives full loss weights.
    line(ax,[(155,54.5),(38,54.5),(38,16),(34,16)],ORANGE,True)
    for c in centers: dot(ax,c,54.5,ORANGE)
    label(ax,18.5,23.5,'Training only',size=9.8,color='#8A4800')
    box(ax,3,10,31,11,'Branch KL\nMSC-full only',ORANGE,'#FFF8EF',9.8)
    line(ax,[(43,8),(38,8),(38,4.5),(34,4.5)],ORANGE,True)
    box(ax,3,1,31,7,'Final CE / KL',ORANGE,'#FFF8EF',9.8)
    # Keep inference parameter count near the panel label without repeating prose.
    label(ax,109,74.8,'',size=9.8)
    save(fig,'fig2_gap_msc_structure')
    return {'width_mm':182,'height_mm':h,'font_pt_min':9.8,'font_pt_main':10,
            'note':'Loss weights remain in existing manuscript caption; final CE/KL uses z, not z_f.'}

if __name__=='__main__':
    assert SPEC['msc_head']['input_dependent_gate'] is False
    assert SPEC['gap_head']['student_parameters']==2677135
    meta={'fig1_training_inference':fig1(),'fig2_gap_msc_structure':fig2(),
          'source_spec_sha256':hashlib.sha256(SPEC_PATH.read_bytes()).hexdigest(),
          'semantic_scope':'Code/configuration-derived diagrams, not experimental observations'}
    (ROOT/'structure_render_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print(json.dumps(meta,indent=2))
