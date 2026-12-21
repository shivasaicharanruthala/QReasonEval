"""Draw Figures 1-6 of the paper into paper/figures/.

The figures plot the values reported in the paper's tables; those values are recomputed from
data/per_problem.jsonl.gz and results/ by scripts/reproduce_stats.py and the scripts listed in docs/REPRODUCE.md.
Later blocks redraw Figures 3-5 in their final versions.
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "paper", "figures")
os.makedirs(OUT, exist_ok=True)
os.chdir(OUT)


def apply_figure_style(sizes=(9, 8, 7), **_):
    base, mid, small = sizes
    plt.rcParams.update({
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "legend.fontsize": mid, "xtick.labelsize": small, "ytick.labelsize": small,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def _noop(*a, **k):
    return {}


set_frame = panel_letter = goodness_arrow = check_figure = render_check = panel_crops = _noop
# ---- from analysis/paper_analysis.ipynb, code cell 24
import os
import numpy as np, matplotlib.pyplot as plt
apply_figure_style(sizes=(9,8,7))
C1,C2,C3='#2F6DB3','#D9622B','#2A9D6F'; GREY='#8C8C8C'
W=6.5

# ---- Figure 1: budget curve
budgets=['2k','4k','6k','8k','12k','16k','none']
awq=[63.8,65.0,64.8,66.0,53.2,39.0,27.8]; bf=[72.4,78.8,83.6,83.8,84.6,85.0,85.2]
fig,ax=plt.subplots(figsize=(W,2.6)); x=np.arange(7)
for ys,c,lab,mk in [(awq,C1,'AWQ-3','o'),(bf,GREY,'BF16','s')]:
    ax.plot(x[:6],ys[:6],color=c,marker=mk,ms=4,lw=1.8)
    ax.plot(x[5:],ys[5:],color=c,lw=1.2,ls='--')
    ax.plot(x[6],ys[6],marker=mk,ms=5,mfc='white',mec=c,mew=1.5,ls='none')
    ax.text(6.12,ys[6],f'{lab} {ys[6]}%',va='center',color=c if c!=GREY else '#5E5E5E',fontsize=9)
ax.set_xticks(x,budgets); ax.set_xlim(-0.3,7.2); ax.set_ylim(0,100)
ax.set_xlabel('Forced thinking budget (tokens); none = unconstrained to the 32k limit')
ax.set_ylabel('MATH-500 accuracy (%)'); ax.margins(0.04)
# Shows: fig1_budget_curve.png: Budget curve: line plot, thinking budget across, accuracy up, AWQ-3 and BF16. AWQ-3 peaks at 66.0% at 8k, falls to 53.2% at 12k and 39.0% at 16k; unconstrained 27.8%.
# Methods:
# 1. MATH-500, R1-Distill-Qwen-1.5B, one sample per problem per budget.
# 2. Budgets 2k-16k use forced termination with a 2,048-token answer allowance.
# 3. The 'none' point is unconstrained generation to the 32k limit, drawn with an open marker and dashed segment.
fig.savefig('fig1_budget_curve.png'); check_figure(fig,'fig1_budget_curve.png',final_width_in=W,min_pt=7); plt.close(fig)

# ---- Figure 2: accuracy change vs tokens saved
pts=[('R1-Distill-1.5B','8k budget',0.700,38.2,(6,4)),('R1-Distill-1.5B','edit',0.690,37.0,(-6,-11)),('R1-Distill-1.5B','edit + 8k',0.865,39.2,(6,-3)),
     ('R1-Distill-1.5B','penalty',0.457,25.6,(6,-3)),('R1-Distill-1.5B','restore 14\u201326',0.550,44.4,(6,0)),('R1-Distill-1.5B','restore 1\u201313',0.258,21.2,(6,-3)),
     ('Qwen3-1.7B','8k budget',0.519,3.0,(6,2)),('Qwen3-1.7B','penalty',0.128,-2.2,(-6,4)),('Qwen3-1.7B','edit',-0.086,-17.2,(6,-3)),('R1-Distill-7B','8k budget',0.216,-2.6,(6,-10))]
sty={'R1-Distill-1.5B':(C1,'o'),'Qwen3-1.7B':(C2,'s'),'R1-Distill-7B':(C3,'^')}
fig,ax=plt.subplots(figsize=(W,3.2))
ax.axhline(0,color='#BBBBBB',lw=0.8,zorder=0)
for m,f,s,d,off in pts:
    c,mk=sty[m]; ax.plot(s*100,d,marker=mk,color=c,ms=6,ls='none')
    ax.annotate(f,(s*100,d),xytext=off,textcoords='offset points',fontsize=8,ha='right' if off[0]<0 else 'left',va='center')
for m,(c,mk) in sty.items(): ax.plot([],[],marker=mk,color=c,ls='none',label=m)
ax.legend(loc='lower right'); ax.set_xlabel('Tokens saved vs AWQ-3 without intervention (%)'); ax.set_ylabel('Accuracy change (points)')
ax.set_xlim(-15,100); ax.set_ylim(-22,50)
# Shows: fig2_tradeoff.png: Accuracy change vs tokens saved: scatter, tokens saved across, accuracy change up, three models. R1-Distill-1.5B interventions gain 21-44 points; Qwen3 budget +3.0, edit -17.2; R1-7B budget -2.6 at 22% saving.
# Methods:
# 1. Single-sample MATH-500 runs (500 problems) per model and intervention.
# 2. Accuracy change and token saving are both relative to the same model's AWQ-3 checkpoint without intervention.
# 3. Token saving = 1 - mean tokens with intervention / mean tokens without.
fig.savefig('fig2_tradeoff.png'); check_figure(fig,'fig2_tradeoff.png',final_width_in=W,min_pt=7); plt.close(fig)

# ---- Figure 3: recoverability
t=['256','1k','2k','4k','8k']; R=[0.94,0.86,0.83,0.70,0.34]; lo=[0.85,0.77,0.73,0.59,0.24]; hi=[1.02,0.97,0.93,0.80,0.44]; cap=[2.7,5.4,8.0,17.7,42.5]; n=[150,148,138,130,120]
fig,ax=plt.subplots(figsize=(W,2.7)); x=np.arange(5)
ax.axhline(1,color='#999999',ls='--',lw=0.9); ax.text(4.15,1.0,'full recovery',va='center',fontsize=8,color='#5E5E5E')
ax.errorbar(x,R,yerr=[np.array(R)-np.array(lo),np.array(hi)-np.array(R)],color=C1,marker='o',ms=5,lw=1.8,capsize=3)
for i in range(5): ax.annotate(f'{R[i]:.2f}',(x[i],R[i]),xytext=(8,-10),textcoords='offset points',fontsize=8)
ax.set_xticks(x,[f'{a}\n(n={b}; cap {c}%)' for a,b,c in zip(t,n,cap)])
ax.set_ylim(0,1.12); ax.set_xlim(-0.3,4.9); ax.set_ylabel('Share of gap recovered (R)')
ax.set_xlabel('AWQ-3 tokens before the switch to BF16 (problems continued; BF16 continuations hitting the 32k limit)')
# Shows: fig3_recoverability.png: Recoverability: line plot with 95% CI, cut point across, share of gap recovered up, one series. R falls from 0.94 at 256 tokens to 0.34 at 8k.
# Methods:
# 1. 150 MATH-500 problems stratified by level; AWQ-3 seed-0 traces cut after t tokens.
# 2. BF16 continues each unfinished trace (seed 1) under a 32k total limit.
# 3. R recomputed at each t on the problems still continued, with BF16 and AWQ-3 from-scratch accuracies on the same problems.
# 4. Error bars: 95% problem-level bootstrap intervals.
fig.savefig('fig3_recoverability.png'); check_figure(fig,'fig3_recoverability.png',final_width_in=W,min_pt=7); plt.close(fig)

# ---- Figure 4: history repair by subgroup
edits=['repeats removed','hedging removed','results only']
g93=[(19.9,12.1,28.2),(17.5,7.8,27.2),(16.7,8.3,25.0)]; g27=[(0.0,-9.3,10.2),(-2.8,-13.0,7.4),(3.7,-4.6,13.0)]
fig,ax=plt.subplots(figsize=(W,2.8)); cols=[C1,C2,C3]; hat=['','///','..']; bw=0.24
for gi,grp in enumerate([g93,g27]):
    for i,(d,l,h) in enumerate(grp):
        xx=gi+(i-1)*bw*1.15
        ax.bar(xx,d,bw,color=cols[i],hatch=hat[i],edgecolor='white',lw=0,label=edits[i] if gi==0 else None)
        ax.plot([xx,xx],[l,h],color='black',lw=1)
        ax.text(xx,h+1.2,f'{d:+.1f}',ha='center',fontsize=8)
ax.axhline(0,color='#777777',lw=0.8)
ax.set_xticks([0,1],['BF16 reference terminates\nbefore 8k (93 problems)','BF16 reference still thinking\nat 8k (27 problems)'])
ax.set_ylabel('Gain over random deletion (points)'); ax.set_ylim(-16,36); ax.legend(loc='upper right',ncol=3)
# Shows: fig4_history_subgroups.png: History repair by subgroup: grouped bars with 95% CI, subgroup across, gain over random deletion up, three edits. Early group +16.7 to +19.9; long-BF16 group -2.8 to +3.7, intervals spanning zero.
# Methods:
# 1. BF16 continues 120 AWQ-3 histories cut at 8k tokens, 4 continuation seeds, averaged per problem.
# 2. Gain = targeted edit minus its random deletion control (results only vs the hedging-matched control).
# 3. Subgroups set by whether BF16's seed-0 trace closed thinking before 8k tokens.
# 4. Error bars: 95% problem-level bootstrap intervals.
fig.savefig('fig4_history_subgroups.png'); check_figure(fig,'fig4_history_subgroups.png',final_width_in=W,min_pt=7); plt.close(fig)

# ---- Figure 5: calibration draws, connected by draw
conds=['None','8k budget','Penalty','Edit','Edit + 8k']
acc={'42':[30.0,65.5,56.5,67.0,68.5],'1':[30.5,65.5,57.0,63.5,65.5],'2':[45.0,68.5,63.5,63.5,63.0],'3':[22.5,63.0,48.5,61.0,61.5],'4':[55.5,72.5,65.0,66.5,64.0]}
fig,ax=plt.subplots(figsize=(W,2.8)); x=np.arange(5)
for k,v in acc.items():
    if k=='42': ax.plot(x,v,color=C1,marker='o',ms=5,lw=2,label='draw 42 (development)',zorder=3)
    else: ax.plot(x,v,color='#A9A9A9',marker='o',ms=3.5,lw=1,alpha=0.9)
ax.plot([],[],color='#A9A9A9',marker='o',ms=3.5,lw=1,label='draws 1\u20134')
sd=[13.3,3.6,6.6,2.5,2.7]
for i in range(5): ax.text(x[i],77.5,f'SD {sd[i]}',ha='center',fontsize=8)
ax.set_xticks(x,conds); ax.set_ylim(15,82); ax.set_ylabel('Accuracy, first 200 (%)'); ax.legend(loc='lower right')
# Shows: fig5_calibration.png: Calibration draws: connected dot plot, condition across, accuracy up, draw 42 and draws 1-4. Untreated spans 22.5-55.5%; SD drops from 13.3 to 2.5-3.6 under budget and edit.
# Methods:
# 1. AWQ-3 R1-Distill-1.5B quantized with five calibration shuffle seeds (42, 1, 2, 3, 4).
# 2. First 200 MATH-500 problems, one sample per problem per draw and condition.
# 3. Lines connect the same draw across conditions; SD is the between-draw standard deviation.
fig.savefig('fig5_calibration.png'); check_figure(fig,'fig5_calibration.png',final_width_in=W,min_pt=7); plt.close(fig)

# ---- Figure 6: layer restoration
rows=[('Random set A (with 27)',True,0.85,0.76,0.94),('Random set W27b (with 27)',True,0.805,0.71,0.90),('Random set W27a (with 27)',True,0.77,0.67,0.87),
      ('Random set X27b',False,0.752,0.65,0.85),('Layers 14\u201326',False,0.673,0.56,0.79),('Random set X27a',False,0.575,0.47,0.68),('Random set B',False,0.513,0.40,0.62),
      ('Layer 27 only',True,0.451,0.33,0.56),('Layers 26\u201327',True,0.451,0.34,0.56),('Layers 1\u201313',False,0.398,0.27,0.51),('Layer 26 only',False,0.15,0.03,0.27)]
fig,ax=plt.subplots(figsize=(W,3.4)); y=np.arange(len(rows))[::-1]
for yi,(lab,h27,s,l,hh) in zip(y,rows):
    c=C1 if lab=='Layer 27 only' else ('#5E5E5E' if h27 else '#C8C8C8')
    ax.barh(yi,s,color=c,height=0.65); ax.plot([l,hh],[yi,yi],color='black',lw=0.9); ax.text(hh+0.015,yi,f'{s:.2f}',va='center',fontsize=8)
ax.set_yticks(y,[r[0] for r in rows]); ax.set_xlim(0,1.05); ax.set_xlabel('Share of AWQ-3 accuracy gap recovered (first 200 problems)')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color='#5E5E5E',label='set includes layer 27'),Patch(color='#C8C8C8',label='set excludes layer 27'),Patch(color=C1,label='layer 27 alone')],loc='lower right')
# Shows: fig6_restoration.png: Layer restoration: horizontal bars with 95% CI, share recovered across, eleven layer sets. Layer 27 alone recovers 0.45; sets with layer 27 0.45-0.85; layer 26 alone 0.15.
# Methods:
# 1. AWQ-3 R1-Distill-1.5B with every tensor of the listed layers restored to BF16.
# 2. Independent 200-problem runs on the first 200 MATH-500 problems, one sample.
# 3. Share = (accuracy - 30.0) / (86.5 - 30.0); error bars are 95% problem-level bootstrap intervals.
fig.savefig('fig6_restoration.png'); check_figure(fig,'fig6_restoration.png',final_width_in=W,min_pt=7); plt.close(fig)

# ---- from analysis/paper_analysis.ipynb, code cell 25
import os
import numpy as np, matplotlib.pyplot as plt
apply_figure_style(sizes=(9,8,7))
C1,C2,C3='#2F6DB3','#D9622B','#2A9D6F'; W=6.5
# ---- Figure 3
t=['256','1k','2k','4k','8k']; R=[0.94,0.86,0.83,0.70,0.34]; lo=[0.85,0.77,0.73,0.59,0.24]; hi=[1.02,0.97,0.93,0.80,0.44]; cap=[2.7,5.4,8.0,17.7,42.5]; n=[150,148,138,130,120]
fig,ax=plt.subplots(figsize=(W,2.9)); x=np.arange(5)
ax.axhline(1,color='#999999',ls='--',lw=0.9); ax.text(4.25,1.0,'full\nrecovery',va='center',fontsize=8,color='#5E5E5E')
ax.errorbar(x,R,yerr=[np.array(R)-np.array(lo),np.array(hi)-np.array(R)],color=C1,marker='o',ms=5,lw=1.8,capsize=3)
for i in range(5): ax.annotate(f'{R[i]:.2f}',(x[i],R[i]),xytext=(-7,0),textcoords='offset points',fontsize=8,ha='right',va='center')
ax.set_xticks(x,[f'{a}\nn = {b}\ncap {c}%' for a,b,c in zip(t,n,cap)])
ax.set_ylim(0,1.12); ax.set_xlim(-0.5,4.8); ax.set_ylabel('Share of gap recovered (R)')
ax.set_xlabel('AWQ-3 tokens before the switch to BF16; problems continued; BF16 continuations hitting the 32k limit')
# Shows: fig3_recoverability.png: Recoverability: line plot with 95% CI, cut point across, share of gap recovered up, one series. R falls from 0.94 at 256 tokens to 0.34 at 8k.
# Changed: tick labels on three lines and value labels moved left of the points to remove overlaps.
# Methods:
# 1. 150 MATH-500 problems stratified by level; AWQ-3 seed-0 traces cut after t tokens.
# 2. BF16 continues each unfinished trace (seed 1) under a 32k total limit.
# 3. R recomputed at each t on the problems still continued, with BF16 and AWQ-3 from-scratch accuracies on the same problems.
# 4. Error bars: 95% problem-level bootstrap intervals.
fig.savefig('fig3_recoverability.png'); check_figure(fig,'fig3_recoverability.png',final_width_in=W,min_pt=7); plt.close(fig)
# ---- Figure 4
edits=['repeats removed','hedging removed','results only']
g93=[(19.9,12.1,28.2),(17.5,7.8,27.2),(16.7,8.3,25.0)]; g27=[(0.0,-9.3,10.2),(-2.8,-13.0,7.4),(3.7,-4.6,13.0)]
fig,ax=plt.subplots(figsize=(W,2.9)); cols=[C1,C2,C3]; hat=['','///','..']; bw=0.24
for gi,grp in enumerate([g93,g27]):
    for i,(d,l,h) in enumerate(grp):
        xx=gi+(i-1)*bw*1.15
        ax.bar(xx,d,bw,color=cols[i],hatch=hat[i],edgecolor='white',lw=0,label=edits[i] if gi==0 else None)
        ax.plot([xx,xx],[l,h],color='black',lw=1)
        ax.text(xx,h+1.5,('+' if d>0 else '')+f'{d:.1f}',ha='center',fontsize=8)
ax.axhline(0,color='#777777',lw=0.8)
ax.set_xticks([0,1],['BF16 reference terminates\nbefore 8k (93 problems)','BF16 reference still thinking\nat 8k (27 problems)'])
ax.set_ylabel('Gain over random deletion (points)'); ax.set_ylim(-16,34)
ax.legend(loc='upper center',bbox_to_anchor=(0.5,1.16),ncol=3)
# Shows: fig4_history_subgroups.png: History repair by subgroup: grouped bars with 95% CI, subgroup across, gain over random deletion up, three edits. Early group +16.7 to +19.9; long-BF16 group -2.8 to +3.7, intervals spanning zero.
# Changed: legend moved above the axes; zero shown as 0.0.
# Methods:
# 1. BF16 continues 120 AWQ-3 histories cut at 8k tokens, 4 continuation seeds, averaged per problem.
# 2. Gain = targeted edit minus its random deletion control (results only vs the hedging-matched control).
# 3. Subgroups set by whether BF16's seed-0 trace closed thinking before 8k tokens.
# 4. Error bars: 95% problem-level bootstrap intervals.
fig.savefig('fig4_history_subgroups.png'); check_figure(fig,'fig4_history_subgroups.png',final_width_in=W,min_pt=7); plt.close(fig)
# ---- Figure 5
conds=['None','8k budget','Penalty','Edit','Edit + 8k']
acc={'42':[30.0,65.5,56.5,67.0,68.5],'1':[30.5,65.5,57.0,63.5,65.5],'2':[45.0,68.5,63.5,63.5,63.0],'3':[22.5,63.0,48.5,61.0,61.5],'4':[55.5,72.5,65.0,66.5,64.0]}
fig,ax=plt.subplots(figsize=(W,2.9)); x=np.arange(5)
for k,v in acc.items():
    if k=='42': ax.plot(x,v,color=C1,marker='o',ms=5,lw=2,label='draw 42 (development)',zorder=3)
    else: ax.plot(x,v,color='#A9A9A9',marker='o',ms=3.5,lw=1)
ax.plot([],[],color='#A9A9A9',marker='o',ms=3.5,lw=1,label='draws 1\u20134')
sd=[13.3,3.6,6.6,2.5,2.7]
for i in range(5): ax.text(x[i],79,f'SD {sd[i]}',ha='center',fontsize=8)
ax.set_xticks(x,conds); ax.set_xlim(-0.45,4.45); ax.set_ylim(15,84); ax.set_ylabel('Accuracy, first 200 (%)'); ax.legend(loc='lower right')
# Shows: fig5_calibration.png: Calibration draws: connected dot plot, condition across, accuracy up, draw 42 and draws 1-4. Untreated spans 22.5-55.5%; SD drops from 13.3 to 2.5-3.6 under budget and edit.
# Changed: wider horizontal limits so the SD labels are not clipped.
# Methods:
# 1. AWQ-3 R1-Distill-1.5B quantized with five calibration shuffle seeds (42, 1, 2, 3, 4).
# 2. First 200 MATH-500 problems, one sample per problem per draw and condition.
# 3. Lines connect the same draw across conditions; SD is the between-draw standard deviation.
fig.savefig('fig5_calibration.png'); check_figure(fig,'fig5_calibration.png',final_width_in=W,min_pt=7); plt.close(fig)

# ---- from analysis/paper_analysis.ipynb, code cell 26
import os
import numpy as np, matplotlib.pyplot as plt
apply_figure_style(sizes=(9,8,7)); C1='#2F6DB3'; W=6.5
t=['256','1k','2k','4k','8k']; R=[0.94,0.86,0.83,0.70,0.34]; lo=[0.85,0.77,0.73,0.59,0.24]; hi=[1.02,0.97,0.93,0.80,0.44]; cap=[2.7,5.4,8.0,17.7,42.5]; n=[150,148,138,130,120]
fig,ax=plt.subplots(figsize=(W,2.9)); x=np.arange(5)
ax.axhline(1,color='#999999',ls='--',lw=0.9); ax.text(4.25,1.0,'full\nrecovery',va='center',fontsize=8,color='#5E5E5E')
ax.errorbar(x,R,yerr=[np.array(R)-np.array(lo),np.array(hi)-np.array(R)],color=C1,marker='o',ms=5,lw=1.8,capsize=3)
for i in range(5): ax.text(x[i]+0.08,lo[i]-0.03,f'{R[i]:.2f}',fontsize=8,ha='left',va='top')
ax.set_xticks(x,[f'{a}\nn = {b}\ncap {c}%' for a,b,c in zip(t,n,cap)])
ax.set_ylim(0,1.12); ax.set_xlim(-0.5,4.8); ax.set_ylabel('Share of gap recovered (R)')
ax.set_xlabel('AWQ-3 tokens before the switch to BF16')
# Shows: fig3_recoverability.png: Recoverability: line plot with 95% CI, cut point across, share of gap recovered up, one series. R falls from 0.94 at 256 tokens to 0.34 at 8k.
# Changed: value labels placed below each interval, shorter axis label.
# Methods:
# 1. 150 MATH-500 problems stratified by level; AWQ-3 seed-0 traces cut after t tokens.
# 2. BF16 continues each unfinished trace (seed 1) under a 32k total limit.
# 3. R recomputed at each t on the problems still continued, with BF16 and AWQ-3 from-scratch accuracies on the same problems.
# 4. Error bars: 95% problem-level bootstrap intervals; tick rows give problems continued and BF16 continuations hitting the 32k limit.
fig.savefig('fig3_recoverability.png'); check_figure(fig,'fig3_recoverability.png',final_width_in=W,min_pt=7); plt.close(fig)