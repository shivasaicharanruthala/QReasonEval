"""Recompute the paper's statistics from data/per_problem.jsonl.gz and results/. Run from the repository root.

Each block is one code cell of analysis/paper_analysis.ipynb, in order. Blocks that start from counts
copied out of the generation runs say so in their first lines.
"""
import os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.makedirs("results/analysis/review_round1", exist_ok=True)
# ---- code cell 4
print('\n===== analysis/paper_analysis.ipynb code cell 4 =====')
import numpy as np, json
from scipy import stats
raw = """awq3_awq3_proj_L14-26_a0.5_plain 33333323333033333133332033332133033023333333312333302333333333133123332333232303133323301333333133333313231232233323331333331033232303110312013213330330310320332223321301103313313032331030100033300310203330000103303003022320330030312203000310031303012003030001110123001213000321300303032113220100103201221123233233332200233323103333320303230232212310032223221033100330003133333333332332323333333033303233132333131333033133331333103333030033022302300202003033311103023331300333332233200002033000023200
awq3_awq3_proj_L14-26_a0.5_plain-bf8192 33332333333033332133233033333233233133331333302133301333333333333133333312131303233333330333333013333313232232332323330333131033232203100313003112230330300330312132310302303333303222330010100033300310203323310103303003013312330130212303000320031303013003033013300113021012010333300303012033200000102311011313323323333012323332103323330303131332123322022123321033000330003233333333332133123333333033303333133333132333133333332133113333030033233301300112003233300103101332311310232330300003033020033001
awq3_noedit_plain-bf8192 33332333333133331333333033233133133023333333332333312333313333132333323313233003123312330333323233233323333233313333332323331013333123201313203223130330122230311303312302103313303030330020200021300310103313000033203003113301332130212302000330022323002003132123110332002003010131300303023233122200102322312323323231333030333323003333321303332032233131021213233133001330003333333333333032330331333023302333330333131323133233330023013311130132333312300000003032220003002332202313331232210203033110032003
bf16_bf16_proj_L14-26_a0.5_plain 33331333333033333333333333333233333333333333313333333333333333333333333303133323133332333333333333333333333233233323332333333333333313200303313303330330320330333333323303133323303031330232221033300300103333100333313003333302331020321313000300033323233113132033330333311323000333301333033323333330233333203333333333332323333332313133321323332333333332333333333033200330003333331333333333332333333033313333331333333333333333333333013333330033333333320211133133330323332331333332333333220203033230013313
bf16_noedit_plain 33333333333233333333333333333333333333333333323333333333333333133233333333333302233333332333333333333303333233333233333333332333333313300323313313330330330331333333333303203333313031331231331033300320303333300333333303333313330330322323101330033333132223133133330133313123010333301313033313231330133333113333333333333323333333303333332323333333333333130333333033000330003333333333333333232333333033303333333333333333333333332333023333330133333333332333123033333233233333323333333333231103033220033313
bf16_noedit_plain-bf8192 33333333333233333333333333333333333333333333332333333333333333333333333323233323333331333333333333333313333233333333333333333333333313301323313313330330330332333333333303103323303030331233331033300320303333310233323203333303330120331313000310033323132213333132330333231133000333300313033223331210123333303333333333333323333333323333332323331331333333032333333133000330103333333333333232331333333033313333332333333333333333333333013333130033333312332333023033333333333332333333333332033303033100033313"""
acc = {}
for line in raw.split("\n"):
    k, v = line.split()
    assert len(v) == 500, (k, len(v))
    acc[k] = np.array([int(c) for c in v]) / 3.0
for k, v in acc.items():
    print(f"{k:45s} mean acc {100*v.mean():.1f}%")

M = 3.0
comps = [("AWQ-3 edit vs 8k budget", "awq3_awq3_proj_L14-26_a0.5_plain", "awq3_noedit_plain-bf8192"),
         ("AWQ-3 edit+8k vs 8k budget", "awq3_awq3_proj_L14-26_a0.5_plain-bf8192", "awq3_noedit_plain-bf8192"),
         ("BF16 8k budget vs no fix", "bf16_noedit_plain-bf8192", "bf16_noedit_plain"),
         ("BF16 edit vs no fix", "bf16_bf16_proj_L14-26_a0.5_plain", "bf16_noedit_plain"),
         ("BF16 edit vs 8k budget", "bf16_bf16_proj_L14-26_a0.5_plain", "bf16_noedit_plain-bf8192")]
rng = np.random.default_rng(0)
rows = []
for name, a, b in comps:
    d = 100 * (acc[a] - acc[b]); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    p_lo = 1 - stats.t.cdf((m + M) / se, n - 1); p_hi = stats.t.cdf((m - M) / se, n - 1)
    tq = stats.t.ppf(0.95, n - 1)
    boot = d[rng.integers(0, n, (10000, n))].mean(1)
    r = dict(comparison=name, n=n, diff=round(m, 2), ci90=[round(m - tq*se, 2), round(m + tq*se, 2)],
             ci90_boot=[round(float(np.percentile(boot, 5)), 2), round(float(np.percentile(boot, 95)), 2)],
             p_tost=round(float(max(p_lo, p_hi)), 4), equivalent_within_3=bool(max(p_lo, p_hi) < 0.05))
    rows.append(r); print(r)
json.dump({"margin_points": M, "method": "paired TOST on per-problem accuracy (3 samples), t-based; bootstrap 90% CI as check",
           "results": rows}, open("tost.json", "w"), indent=2)


# ---- code cell 5
print('\n===== analysis/paper_analysis.ipynb code cell 5 =====')
import json, numpy as np
from scipy.stats import binomtest
V = json.loads(r'''{"awq3@256":{"cont_bf16":"111111110111111111111111111111111111111101011101111111110101111110110101111100111111011001011100111111111111111111110111111111111111100111111110000101","cont_awq3":"101000100101000011000000001001001011100100010000101000100100000000000001000110000000001000000000100000100000100001010011000100001110100100000010000100","scratch_bf16":"111111111111111111111101111111111111111111011111111111101101011100110101111110111111011011011111111111111111111111110111111111111111111111011110000111","scratch_awq3":"010000000100000111100100101111000101001000000101100100000001000000000000010000101100000000000000000000001001000000010110100100011010100001000000000100","capped_bf16":"000000000000000000000000000000000000000000000000000000000000000000000010000000000000000000100010000000000000000000000000000000000000000000000000100000"},"awq3@1024":{"cont_bf16":"1111100101111111111111111111111111111011111111011111111001011110010010111011011111100100101111011111111111111110101011111110111111101101111110100101","cont_awq3":"1110001001100001111011000101010000011011000010011001000000000000000000000011010100000000000000000000001110000100001010100100001111100000001000000100","scratch_bf16":"1111111111111111111111011111111111111111110111111111111011001110011010111111011111101101101111111111111111111111111011111111111111111111011110000111","scratch_awq3":"0100000001000001111001001011110001010010000001011001000000000000000000001000010110000000000000000000000100100000001010100100011010100001000000000100","capped_bf16":"0000011000000000000000000000000000000000000000000000000000000001000100000000100000010000010000000000000000000000000000000000000000000000000000010000"},"awq3@2048":{"cont_bf16":"111110010111111111111111111111111011110111011110101010011100100111111110111110011001001010011111011111110011011101111111101111111110100111","cont_awq3":"001110000000111111000101011001001001000000000010000000001000000000000110101000000000000000000000000000010000010000100011000000001000000100","scratch_bf16":"111111111111111111101111111111111111110111111111110110011100110101111110111111011011011111111111111111111111011111111111111111011110000111","scratch_awq3":"010000000000001100100101111000100010000001010010000000000000000000010000101100000000000000000000000010000000010100100010000001000000000100","capped_bf16":"000001101000000000000000000000000000000000000000000000000000001000000001000001100010100000000000100000000000000000000000000000000000010000"},"awq3@4096":{"cont_bf16":"0110001010010011111101111111110100110111111110100111101001011100101111110010010111111101000111111001110110111110100111010110000110","cont_awq3":"0000000000000001011010010100000000000100100100000010000000000100001000000000000000000000000010100000000010010000000001000000000101","scratch_bf16":"1111111111111111011111111111111101111111111101100111001101011111101111110110110111111111111111111111110111111111111111011110000111","scratch_awq3":"0000000000000001001010001000100000010100100000000000000000000100001011000000000000000000000000100000000010010000000001000000000100","capped_bf16":"1001010001101100000010000000000001000000000000000000000010000001010000000000001000000010111000000110000000000001001000001000010000"},"awq3@8192":{"cont_bf16":"001000101000000011111010100100100110000000000110000100110010111101100000101001010000111000000001000000000000100010000001","cont_awq3":"000000000000000000000000100000100100000000000000000000000010000000000000000000000000000000000000000000000000000000000000","scratch_bf16":"111111111111111011111111111101111111111011001110010101111110111101101101111111111111111111111101111111111111101111000011","scratch_awq3":"000000000000000000000000100000010100000000000000000000010000010000000000000000000000001000000000001000000000100000000000","capped_bf16":"110111000101110100000000010001000001111111001001010011000100000010000110000000101111000111101110110101111000001100101000"},"bf16@256":{"cont_bf16":"111111110111011111111111111111111111111111010101111111110101111100110111110110111101001011010111111111111111111111110111101111111111111111111110100111","cont_awq3":"111000100111001111001000000000000010011001000000010110000101000000010000000010001000001000000000000000100000100101010110000100000100000001000010000100","scratch_bf16":"111111111111111111111101111111111111111111011111111111101101011100110101111110111111011011011111111111111111111111110111111111111111111111011110000111","scratch_awq3":"010000000100000111100100101111000101001000000101100100000001000000000000010000101100000000000000000000001001000000010110100100011010100001000000000100","capped_bf16":"000000000000000000000000000000000000000000001000000000000010000000000000001001000000000000000000000000000000000000000000000000000000000000000000000000"},"bf16@1024":{"cont_bf16":"1111101111111110111111111111111101110111111110101111011010111110011111101100101110111111111111111111111011111111111111011101110000111","cont_awq3":"1001000111111100000011010111110101100110001000100110111010000010000110000100100000100000011110010110111011111101001110000101000000000","scratch_bf16":"1111111111111110111111111111111101111111111101100110011010111111011111101101101111111111111111111111111011111111111111111101110000111","scratch_awq3":"1000001000110010010111000101010000010110000000000000000000001000010110000000000000000000000100100000001010100100011010000100000000100","capped_bf16":"0000000000000000000000000000000000000000000000000000000100000000000000000000010001000000000000000000000000000000000000000010000010000"}}''')
rng = np.random.default_rng(0)
arr = lambda s: np.array([int(c) for c in s])
B = 5000
print("AWQ-3 prefix -> continuation (same problems at each t; F0 = BF16 from scratch on them)")
rows = []
for t in [256, 1024, 2048, 4096, 8192]:
    v = {k: arr(s) for k, s in V[f"awq3@{t}"].items()}
    QF, QQ, F0, Q0, cap = v["cont_bf16"], v["cont_awq3"], v["scratch_bf16"], v["scratch_awq3"], v["capped_bf16"]
    n = len(QF)
    R = (QF.mean() - QQ.mean()) / (F0.mean() - QQ.mean())
    idx = rng.integers(0, n, (B, n))
    Rb = (QF[idx].mean(1) - QQ[idx].mean(1)) / (F0[idx].mean(1) - QQ[idx].mean(1))
    lo, hi = np.percentile(Rb, [2.5, 97.5])
    # QF vs F0 on the same problems: how much the AWQ-3 history costs BF16
    b = int(((F0 == 1) & (QF == 0)).sum()); c = int(((F0 == 0) & (QF == 1)).sum())
    p = binomtest(b, b + c).pvalue if b + c else 1.0
    rows.append((t, n, QF.mean(), QQ.mean(), F0.mean(), R, lo, hi, cap.mean(), b, c, p))
    print(f" t={t:5d} n={n:3d}  Q->F {100*QF.mean():5.1f}%  Q->Q {100*QQ.mean():5.1f}%  BF16 scratch {100*F0.mean():5.1f}%  "
          f"R={R:.2f} [{lo:.2f},{hi:.2f}]  Q->F capped {100*cap.mean():4.1f}%  Q->F vs scratch: -{b}/+{c} p={p:.2g}")

# nested-set trend: problems still thinking at 8192 in the AWQ-3 trace were thinking at every earlier t;
# identify them by matching on the shared scratch vectors is not possible, so use the stacked sets' nesting:
# the 8192 set is a subset of every earlier set. Compare Q->F at 256 vs 8192 on the 8192 problems via order:
# continued sets are prefixes in sorted-id order only if nested -> check by scratch_bf16 alignment instead.
print()
print("BF16 prefix -> continuation (does a clean history save AWQ-3?)")
for t in [256, 1024]:
    v = {k: arr(s) for k, s in V[f"bf16@{t}"].items()}
    FF, FQ, F0, Q0 = v["cont_bf16"], v["cont_awq3"], v["scratch_bf16"], v["scratch_awq3"]
    b = int(((FQ == 1) & (Q0 == 0)).sum()); c = int(((FQ == 0) & (Q0 == 1)).sum())
    print(f" t={t:5d} n={len(FF)}  F->F {100*FF.mean():5.1f}%  F->Q {100*FQ.mean():5.1f}%  AWQ-3 scratch {100*Q0.mean():5.1f}%  "
          f"F->Q vs AWQ-3 scratch: +{b}/-{c} p={binomtest(b, b+c).pvalue:.2g}")


# ---- code cell 6
print('\n===== analysis/paper_analysis.ipynb code cell 6 =====')
from scipy.stats import binomtest
pairs = {  # (b, c) from stageG_collect: b = first right & second wrong, c = first wrong & second right
 "7B AWQ-3 vs BF16 (470 vs 445 of 500)": (8, 33),
 "7B AWQ-3+8k vs AWQ-3": (15, 28),
 "7B BF16+8k vs BF16": (10, 23),
 "AIME AWQ-3 8k: 4k vs 2k answer": (10, 23),
 "AIME BF16 8k: 4k vs 2k answer": (27, 10),
 "AIME edit+8k: 4k vs 2k answer": (20, 8),
 "AIME GPTQ-3 8k: 4k vs 2k answer": (20, 15),
 "AIME AWQ-3 8k(4k ans) vs AWQ-3 none": (11, 9),
 "AIME edit+8k vs AWQ-3 8k (both 4k ans)": (16, 3),
}
for k, (b, c) in pairs.items():
    print(f"{k:42s} b={b:3d} c={c:3d}  net {b-c:+d}  p={binomtest(b, b+c).pvalue:.3g}")


# ---- code cell 7
print('\n===== analysis/paper_analysis.ipynb code cell 7 =====')
from scipy.stats import binomtest
bf, aw, b8 = 457/500, 224/500, 239/500
print(f"Qwen3 BF16 {100*bf:.1f}%  AWQ-3 {100*aw:.1f}%  AWQ-3+8k {100*b8:.1f}%")
print("AWQ-3 vs BF16 p =", binomtest(3, 239).pvalue)
print("AWQ-3+8k vs AWQ-3 (b=47, c=32) p =", round(binomtest(47, 79).pvalue, 3))
print("gap recovered by 8k budget:", round((b8 - aw) / (bf - aw), 3))
print("R1-1.5B for comparison (MATH-500, 1 sample): gap recovered", round((0.660 - 0.278) / (0.852 - 0.278), 3))


# ---- code cell 11
print('\n===== analysis/paper_analysis.ipynb code cell 11 =====')
import gzip, json, collections, numpy as np, pandas as pd
recs=[json.loads(l) for l in gzip.open('data/per_problem.jsonl.gz','rt')]
hist=pd.DataFrame([r for r in recs if r['file'].startswith('history_repair/')])
runs=pd.DataFrame([r for r in recs if not r['file'].startswith('history_repair/')])
print(len(hist), len(runs))
print(hist.groupby(['file','t']).size().to_string())
# AIME inventory
a=runs[runs.file.str.startswith('aime_')]
print(a.groupby('file').agg(n=('problem_id','size'),probs=('problem_id','nunique'),samples=('sample','nunique')).to_string())

# ---- code cell 12
print('\n===== analysis/paper_analysis.ipynb code cell 12 =====')
import gzip, json, numpy as np, pandas as pd
recs=[json.loads(l) for l in gzip.open('data/per_problem.jsonl.gz','rt')]
hist=pd.DataFrame([r for r in recs if r['file'].startswith('history_repair/')])
rng=np.random.default_rng(0)
def boot_ci(x,B=10000):
    x=np.asarray(x,float); idx=rng.integers(0,len(x),(B,len(x))); m=x[idx].mean(1); return np.percentile(m,[2.5,97.5])
def signflip(x,B=20000):
    x=np.asarray(x,float); s=rng.choice([-1,1],(B,len(x))); null=np.abs((s*x).mean(1)); return (np.sum(null>=abs(x.mean()))+1)/(B+1)
# AWQ-3 histories, BF16 continuation, t=8k, seeds 1-4
awq_files=['history_repair/bf16_cont.jsonl']+[f'history_repair/bf16_cont_t8k_s{s}.jsonl' for s in (2,3,4)]
A=hist[(hist.file.isin(awq_files))&(hist.t==8192)].copy()
A['tok_kept']=A.prefix_tokens/8192; A['chr_kept']=A.prefix_chars/A.orig_chars
order=['original','dedup','rand_dedup','recheck','rand_recheck','compressed','bf16_clean']
tab=A.groupby('variant').agg(n=('correct','size'),chars_kept=('chr_kept','mean'),tokens_kept=('tok_kept','mean'),mean_prefix_tokens=('prefix_tokens','mean'),acc=('correct','mean')).reindex(order)
print(tab.round(3).to_string())
# per-problem token gap targeted vs its random control
pp=A[A.file=='history_repair/bf16_cont.jsonl'].pivot_table(index='problem_id',columns='variant',values='prefix_tokens')
for t,r in [('dedup','rand_dedup'),('recheck','rand_recheck'),('compressed','rand_recheck')]:
    d=pp[t]-pp[r]; print(f'{t} - {r}: mean token diff {d.mean():.0f}, median {d.median():.0f}, mean |diff| share of 8k {np.abs(d).mean()/8192:.3f}')
# Matched-problem analysis: BF16 histories (bf16hist_bf16cont s1-4) vs AWQ histories on the same problems
B=hist[hist.file.str.startswith('history_repair/bf16hist')&(hist.t==8192)]
probs=sorted(set(B.problem_id)); print('BF16-history problems at 8k:',len(probs))
Am=A[A.problem_id.isin(probs)]
print('AWQ-history problems among them:', Am.problem_id.nunique())
def pmean(D): return D.groupby(['problem_id','variant']).correct.mean().unstack()
pa,pb=pmean(Am),pmean(B)
common=sorted(set(pa.index)&set(pb.index)); pa,pb=pa.loc[common],pb.loc[common]
print('matched n =',len(common))
print('acc on matched problems  AWQ-hist:',pa[[v for v in order if v in pa]].mean().round(3).to_dict())
print('acc on matched problems  BF16-hist:',pb[[v for v in order if v in pb]].mean().round(3).to_dict())
res=[]
for v in ['dedup','rand_dedup','recheck','rand_recheck','compressed']:
    da=pa[v]-pa['original']; db=pb[v]-pb['original']; dd=da-db
    res.append(dict(variant=v,benefit_awq=da.mean()*100,benefit_bf16=db.mean()*100,excess=dd.mean()*100,ci=tuple(np.round(boot_ci(dd)*100,1)),p=signflip(dd)))
# targeted-minus-random, AWQ vs BF16 (difference in differences net of length)
for t,r in [('dedup','rand_dedup'),('recheck','rand_recheck')]:
    da=pa[t]-pa[r]; db=pb[t]-pb[r]; dd=da-db
    res.append(dict(variant=f'{t} minus {r}',benefit_awq=da.mean()*100,benefit_bf16=db.mean()*100,excess=dd.mean()*100,ci=tuple(np.round(boot_ci(dd)*100,1)),p=signflip(dd)))
R=pd.DataFrame(res); print(R.round(3).to_string())
# BF16-history token/char retention
B2=B.copy(); B2['tok_kept']=B2.prefix_tokens/8192; B2['chr_kept']=B2.prefix_chars/B2.orig_chars
print(B2.groupby('variant')[['chr_kept','tok_kept']].mean().round(3).to_string())
tab.to_csv('results/analysis/review_round1/history_token_retention.csv'); R.to_csv('results/analysis/review_round1/history_matched.csv',index=False)

# ---- code cell 13
print('\n===== analysis/paper_analysis.ipynb code cell 13 =====')
import gzip, json, numpy as np, pandas as pd
recs=[json.loads(l) for l in gzip.open('data/per_problem.jsonl.gz','rt')]
hist=pd.DataFrame([r for r in recs if r['file'].startswith('history_repair/')])
runs=pd.DataFrame([r for r in recs if not r['file'].startswith('history_repair/')])
rng=np.random.default_rng(1)
def bci(x,B=10000):
    x=np.asarray(x,float); i=rng.integers(0,len(x),(B,len(x))); return np.percentile(x[i].mean(1),[2.5,97.5])
def sf(x,B=20000):
    x=np.asarray(x,float); s=rng.choice([-1,1],(B,len(x))); return (np.sum(np.abs((s*x).mean(1))>=abs(x.mean()))+1)/(B+1)
# 1) repair benefit on the 27 'BF16-still-thinking' problems vs the other 93
awq_files=['history_repair/bf16_cont.jsonl']+[f'history_repair/bf16_cont_t8k_s{s}.jsonl' for s in (2,3,4)]
A=hist[(hist.file.isin(awq_files))&(hist.t==8192)]
hard=set(hist[hist.file.str.startswith('history_repair/bf16hist')&(hist.t==8192)].problem_id)
P=A.groupby(['problem_id','variant']).correct.mean().unstack()
for name,mask in [('27 BF16-still-thinking',P.index.isin(hard)),('other 93',~P.index.isin(hard))]:
    Q=P[mask]; print(name, len(Q), {v:round(Q[v].mean()*100,1) for v in ['original','dedup','rand_dedup','recheck','rand_recheck','compressed']})
    for t,r in [('dedup','rand_dedup'),('recheck','rand_recheck'),('compressed','rand_recheck')]:
        d=Q[t]-Q[r]; print(f'   {t}-{r}: {d.mean()*100:+.1f} CI {np.round(bci(d)*100,1)} p={sf(d):.4f}')
# 2) main 3-sample table
F={'AWQ-3 none':'math500_r1-distill-qwen-1.5b_awq3_noedit_plain','AWQ-3 8k':'math500_r1-distill-qwen-1.5b_awq3_noedit_plain-bf8192',
   'AWQ-3 edit':'math500_r1-distill-qwen-1.5b_awq3_awq3_proj_L14-26_a0.5_plain','AWQ-3 edit+8k':'math500_r1-distill-qwen-1.5b_awq3_awq3_proj_L14-26_a0.5_plain-bf8192',
   'AWQ-3 penalty':'math500_r1-distill-qwen-1.5b_awq3_noedit_mp3','BF16 none':'math500_r1-distill-qwen-1.5b_bf16_noedit_plain',
   'BF16 8k':'math500_r1-distill-qwen-1.5b_bf16_noedit_plain-bf8192','BF16 edit':'math500_r1-distill-qwen-1.5b_bf16_bf16_proj_L14-26_a0.5_plain'}
M={}
for k,stem in F.items():
    d=runs[runs.file.isin([stem+'_s0.jsonl',stem+'_s1k2.jsonl'])].copy()
    d['tok']=d.total_tokens
    M[k]=d
    print(k, len(d), d.problem_id.nunique(), 'samples/problem', d.groupby('problem_id').size().value_counts().to_dict(), 'acc %.1f'%(d.correct.mean()*100), 'tok %.0f'%d.tok.mean())
pc={k:v.groupby('problem_id').correct.mean() for k,v in M.items()}
pt={k:v.groupby('problem_id').tok.mean() for k,v in M.items()}
ids=sorted(set.intersection(*[set(s.index) for s in pc.values()])); print('common problems',len(ids))
C=pd.DataFrame({k:v.loc[ids] for k,v in pc.items()}); T=pd.DataFrame({k:v.loc[ids] for k,v in pt.items()})
B=10000; idx=rng.integers(0,len(ids),(B,len(ids)))
Cv,Tv=C.values,T.values; cols=list(C.columns)
def col(n): return cols.index(n)
mc=Cv[idx].mean(1); mt=Tv[idx].mean(1)
rows=[]
for fx in ['AWQ-3 8k','AWQ-3 edit','AWQ-3 edit+8k','AWQ-3 penalty']:
    R=(mc[:,col(fx)]-mc[:,col('AWQ-3 none')])/(mc[:,col('BF16 none')]-mc[:,col('AWQ-3 none')])
    S=1-mt[:,col(fx)]/mt[:,col('AWQ-3 none')]
    R0=(C[fx].mean()-C['AWQ-3 none'].mean())/(C['BF16 none'].mean()-C['AWQ-3 none'].mean()); S0=1-T[fx].mean()/T['AWQ-3 none'].mean()
    rows.append(dict(fix=fx,acc=C[fx].mean()*100,tok=T[fx].mean(),R=R0,R_ci=np.round(np.percentile(R,[2.5,97.5]),2),S=S0,S_ci=np.round(np.percentile(S,[2.5,97.5]),3)))
print(pd.DataFrame(rows).round(3).to_string())
print('edit+8k token saving vs 8k budget: %.3f'%(1-T['AWQ-3 edit+8k'].mean()/T['AWQ-3 8k'].mean()))
# transitions: per problem majority-correct (>=2/3) between conditions
def trans(a,b):
    x=(C[a]>=2/3); y=(C[b]>=2/3); return dict(pair=f'{a} -> {b}', wrong_to_right=int((~x&y).sum()), right_to_wrong=int((x&~y).sum()), both_right=int((x&y).sum()), both_wrong=int((~x&~y).sum()))
print(pd.DataFrame([trans('AWQ-3 none','AWQ-3 8k'),trans('AWQ-3 8k','AWQ-3 edit+8k'),trans('AWQ-3 8k','AWQ-3 edit'),trans('AWQ-3 8k','AWQ-3 penalty'),trans('AWQ-3 8k','BF16 none')]).to_string())
pd.DataFrame(rows).to_csv('results/analysis/review_round1/main_RS_ci.csv',index=False)
# 3) short-m@k (Hassid et al.), k=3, from the 3 samples
def short(df,m):
    out=[];toks=[];tot=[]
    for pid,g in df.groupby('problem_id'):
        g=g[g.finished_thinking==True].sort_values('thinking_tokens')
        allg=df[df.problem_id==pid]
        if len(g)==0: out.append(False); toks.append(allg.total_tokens.max()); tot.append(allg.total_tokens.sum()); continue
        sel=g.head(m)
        votes=sel.pred.fillna('∅').value_counts()
        top=votes.index[0]; corr=bool(sel[sel.pred.fillna('∅')==top].correct.iloc[0])
        out.append(corr); toks.append(sel.thinking_tokens.max()); tot.append(3*sel.thinking_tokens.max())
    return np.mean(out)*100, np.mean(toks), np.mean(tot)
for k in ['AWQ-3 none','BF16 none','AWQ-3 edit']:
    d=M[k][M[k].problem_id.isin(ids)]
    for m in (1,2,3):
        a,t,tt=short(d,m); print(f'{k}: short-{m}@3 acc {a:.1f}  thinking len of m-th shortest {t:.0f}  approx total compute (3 x) {tt:.0f}')
    print(f'{k}: single sample mean acc {d.correct.mean()*100:.1f}, majority@3 over all samples incl unfinished:',
          round(np.mean([ (g.pred.fillna('∅').value_counts().index[0]!='∅') and bool(g[g.pred.fillna('∅')==g.pred.fillna('∅').value_counts().index[0]].correct.iloc[0]) for _,g in d.groupby('problem_id')])*100,1))

# ---- code cell 14
print('\n===== analysis/paper_analysis.ipynb code cell 14 =====')
import gzip, json, numpy as np, pandas as pd, itertools
recs=[json.loads(l) for l in gzip.open('data/per_problem.jsonl.gz','rt')]
runs=pd.DataFrame([r for r in recs if not r['file'].startswith('history_repair/')])
rng=np.random.default_rng(2)
def sf(x,B=20000):
    x=np.asarray(x,float); s=rng.choice([-1,1],(B,len(x))); return (np.sum(np.abs((s*x).mean(1))>=abs(x.mean()))+1)/(B+1)
def load(stem): return runs[runs.file.isin([stem+'_s0.jsonl',stem+'_s1k2.jsonl'])]
def short1(d):
    acc=[];lat=[];comp=[]
    for pid,g in d.groupby('problem_id'):
        f=g[g.finished_thinking==True]
        if len(f)==0: acc.append(False); lat.append(g.total_tokens.max()); comp.append(g.total_tokens.sum()); continue
        s=f.sort_values('thinking_tokens').iloc[0]
        acc.append(bool(s.correct)); lat.append(s.total_tokens); comp.append(3*s.total_tokens)
    return round(np.mean(acc)*100,1), round(np.mean(lat)), round(np.mean(comp))
for name,stem in [('AWQ-3 none','math500_r1-distill-qwen-1.5b_awq3_noedit_plain'),('AWQ-3 8k','math500_r1-distill-qwen-1.5b_awq3_noedit_plain-bf8192'),
                  ('AWQ-3 edit','math500_r1-distill-qwen-1.5b_awq3_awq3_proj_L14-26_a0.5_plain'),('AWQ-3 edit+8k','math500_r1-distill-qwen-1.5b_awq3_awq3_proj_L14-26_a0.5_plain-bf8192'),
                  ('BF16 none','math500_r1-distill-qwen-1.5b_bf16_noedit_plain')]:
    d=load(stem); print(name,'short-1@3 (acc, tokens of chosen sample, ~total compute):',short1(d),' single-sample acc %.1f tokens %.0f'%(d.correct.mean()*100,d.total_tokens.mean()))
# AIME
a=runs[runs.file.str.startswith('aime_')]
summ=a.groupby('file').agg(acc=('correct','mean'),tok=('total_tokens','mean'),cap=('hit_cap','mean'),n=('problem_id','nunique'))
summ['acc']=(summ.acc*100).round(1); print(summ.to_string())
def pa(f): return a[a.file==f].groupby('problem_id').correct.mean()
e4='aime_r1-distill-qwen-1.5b_awq3_awq3_proj_L14-26_a0.5_plain-bf8192a4096_s0k4.jsonl'; b4='aime_r1-distill-qwen-1.5b_awq3_noedit_plain-bf8192a4096_s0k4.jsonl'
d=(pa(e4)-pa(b4)).dropna(); print('AIME edit+8k vs 8k (4k answer):', round(d.mean()*100,1),'pts, sign-flip p=%.4f, n=%d'%(sf(d),len(d)), 'problems differing:',int((d!=0).sum()))
# Calibration ranking matrix
S=json.load(open('results/pod_snapshot_2026-12-20/stageI_stats.json'))['calibration_rankings_first200']
acc=pd.DataFrame(S['acc']).T; tok=pd.DataFrame(S['tokens']).T
print(acc.to_string()); print(tok.to_string())
fixes=['b8k','penalty','edit','edit_b8k']
print('ranks (1=best) of fixes per draw:'); print(acc[fixes].rank(axis=1,ascending=False,method='min').to_string())
def taua(x,y):
    c=d_=0
    for i,j in itertools.combinations(range(len(x)),2):
        s=np.sign(x[i]-x[j])*np.sign(y[i]-y[j]); c+=s>0; d_+=s<0
    return (c-d_)/(len(x)*(len(x)-1)/2)
def taub(x,y):
    from scipy.stats import kendalltau; return kendalltau(x,y).statistic
ta=[taua(acc.loc[p,fixes].values,acc.loc[q,fixes].values) for p,q in itertools.combinations(acc.index,2)]
tb=[taub(acc.loc[p,fixes].values,acc.loc[q,fixes].values) for p,q in itertools.combinations(acc.index,2)]
t5=[taua(acc.loc[p,['none']+fixes].values,acc.loc[q,['none']+fixes].values) for p,q in itertools.combinations(acc.index,2)]
print('tau-a 4 fixes mean %.2f range %.2f..%.2f; tau-b 4 fixes mean %.2f; tau-a incl no-fix mean %.2f'%(np.mean(ta),min(ta),max(ta),np.nanmean(tb),np.mean(t5)))
print('SD across draws:', acc.std(ddof=1).round(1).to_dict(), 'range:', {c:(acc[c].min(),acc[c].max()) for c in acc})

# ---- code cell 15
print('\n===== analysis/paper_analysis.ipynb code cell 15 =====')
a=runs[runs.file.str.startswith('aime_')]
def pa(tag): return a[a.file==f'aime_r1-distill-qwen-1.5b_{tag}_s0k4.jsonl'].groupby('problem_id').correct.mean()
for lab,x,y in [('BF16 budget: 4k vs 2k answer','bf16_noedit_plain-bf8192a4096','bf16_noedit_plain-bf8192'),
                ('AWQ-3 budget: 4k vs 2k answer','awq3_noedit_plain-bf8192a4096','awq3_noedit_plain-bf8192'),
                ('AWQ-3 edit+budget: 4k vs 2k answer','awq3_awq3_proj_L14-26_a0.5_plain-bf8192a4096','awq3_awq3_proj_L14-26_a0.5_plain-bf8192'),
                ('AWQ-3 budget(4k) vs none','awq3_noedit_plain-bf8192a4096','awq3_noedit_plain'),
                ('AWQ-3 budget(2k) vs none','awq3_noedit_plain-bf8192','awq3_noedit_plain'),
                ('AWQ-3 edit+budget(4k) vs budget(4k)','awq3_awq3_proj_L14-26_a0.5_plain-bf8192a4096','awq3_noedit_plain-bf8192a4096')]:
    d=(pa(x)-pa(y)).dropna(); print(f'{lab}: {d.mean()*100:+.1f} pts, problem-level sign-flip p={sf(d):.3f}, problems differing {int((d!=0).sum())}/60')

# ---- code cell 16
print('\n===== analysis/paper_analysis.ipynb code cell 16 =====')
s0=runs[runs.file.str.endswith('_s0.jsonl')]
g=s0.groupby('file').agg(n=('problem_id','nunique'),acc=('correct','mean'),tok=('total_tokens','mean'),cap=('hit_cap','mean'))
g['acc']=(g.acc*100).round(1); g['cap']=(g.cap*100).round(1); g['tok']=(g.tok/1000).round(1)
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',95)
print(g[g.index.str.startswith(('math500','gsm8k'))].to_string())

# ---- code cell 17
print('\n===== analysis/paper_analysis.ipynb code cell 17 =====')
x=g[g.index.str.contains('r1-distill-qwen-1.5b_awq3_') & g.index.str.startswith('math500')]
print(x.to_string())
print(g[g.index.str.contains('restoreAll')].to_string())

# ---- code cell 18
print('\n===== analysis/paper_analysis.ipynb code cell 18 =====')
S=json.load(open('results/pod_snapshot_2026-12-20/stageI_stats.json'))
for r in S['recovery_vs_tokens']: print(r)
print(S['repair_awq_hist_8k_4seeds'].keys())

# ---- code cell 19
print('\n===== analysis/paper_analysis.ipynb code cell 19 =====')
import gzip, json, numpy as np, pandas as pd
if 'runs' not in globals():
    recs=[json.loads(l) for l in gzip.open('data/per_problem.jsonl.gz','rt')]
    runs=pd.DataFrame([r for r in recs if not r['file'].startswith('history_repair/')])
rng=np.random.default_rng(3)
F={'AWQ-3 none':'math500_r1-distill-qwen-1.5b_awq3_noedit_plain','AWQ-3 8k':'math500_r1-distill-qwen-1.5b_awq3_noedit_plain-bf8192',
   'AWQ-3 edit':'math500_r1-distill-qwen-1.5b_awq3_awq3_proj_L14-26_a0.5_plain','AWQ-3 edit+8k':'math500_r1-distill-qwen-1.5b_awq3_awq3_proj_L14-26_a0.5_plain-bf8192',
   'AWQ-3 penalty':'math500_r1-distill-qwen-1.5b_awq3_noedit_mp3','BF16 none':'math500_r1-distill-qwen-1.5b_bf16_noedit_plain',
   'BF16 8k':'math500_r1-distill-qwen-1.5b_bf16_noedit_plain-bf8192','BF16 edit':'math500_r1-distill-qwen-1.5b_bf16_bf16_proj_L14-26_a0.5_plain'}
for k,stem in F.items():
    d=runs[runs.file.isin([stem+'_s0.jsonl',stem+'_s1k2.jsonl'])]
    p=d.groupby('problem_id').correct.mean().values
    i=rng.integers(0,len(p),(10000,len(p)))
    lo,hi=np.percentile(p[i].mean(1),[2.5,97.5])*100
    print(f'{k}: {p.mean()*100:.1f} [{lo:.1f}, {hi:.1f}]  tokens {d.total_tokens.mean():.0f}')

# ---- code cell 20
print('\n===== analysis/paper_analysis.ipynb code cell 20 =====')
import gzip, json, numpy as np, pandas as pd, itertools
if 'runs' not in globals():
    recs=[json.loads(l) for l in gzip.open('data/per_problem.jsonl.gz','rt')]
    runs=pd.DataFrame([r for r in recs if not r['file'].startswith('history_repair/')])
    hist=pd.DataFrame([r for r in recs if r['file'].startswith('history_repair/')])
P='math500_r1-distill-qwen-1.5b_'
def f(stem): return runs[runs.file==P+stem+'_s0.jsonl']
# 1) AWQ-3 no fix: cap vs thinking-not-closed
d=f('awq3_noedit_plain'); e=d[~d.correct]
print('AWQ-3 none n',len(d),'errors',len(e),'hit_cap',int(d.hit_cap.sum()),'not finished thinking',int((~d.finished_thinking.astype(bool)).sum()),
      'errors not finished',int((~e.finished_thinking.astype(bool)).sum()),
      'not finished & not capped',int(((~d.finished_thinking.astype(bool))&(~d.hit_cap.astype(bool))).sum()),
      'capped but finished',int((d.finished_thinking.astype(bool)&d.hit_cap.astype(bool)).sum()))
x=d[(~d.finished_thinking.astype(bool))&(~d.hit_cap.astype(bool))]
print(' not-finished-not-capped token stats:',x.total_tokens.describe()[['min','50%','max']].to_dict() if len(x) else None)
# 2) 8k budget
b=f('awq3_noedit_plain-bf8192'); eb=b[~b.correct]
print('8k budget n',len(b),'errors',len(eb),'hit_cap',int(b.hit_cap.sum()),'hit_cap among errors',int(eb.hit_cap.sum()),'hit_cap among correct',int(b[b.correct].hit_cap.sum()))
# 3) BF16 correctness for the 93/27 groups (BF16 source traces used by history repair = bf16hist seed? use 3-sample BF16 runs)
hard=set(hist[hist.file.str.startswith('history_repair/bf16hist')&(hist.t==8192)].problem_id)
A=hist[hist.file.isin(['history_repair/bf16_cont.jsonl'])&(hist.t==8192)]
ids=set(A.problem_id); easy=ids-hard
bf=runs[runs.file.isin([P+'bf16_noedit_plain_s0.jsonl',P+'bf16_noedit_plain_s1k2.jsonl'])]
pb=bf.groupby('problem_id').correct.mean()
print('BF16 3-sample accuracy: 93 group %.1f%%, 27 group %.1f%%'%(pb.loc[sorted(easy)].mean()*100, pb.loc[sorted(hard)].mean()*100))
print('BF16 s0 trace finished<8k thinking tokens & correct among 93:', 
      round(bf[(bf.file.str.endswith('_s0.jsonl'))&bf.problem_id.isin(easy)].correct.mean()*100,1))
# 4) sampling disagreement vs intervention disagreement (per-sample correctness)
def load3(stem):
    dd=runs[runs.file.isin([P+stem+'_s0.jsonl',P+stem+'_s1k2.jsonl'])].copy()
    dd['k']=dd.file.str.endswith('_s0.jsonl').map({True:0,False:1})*10+dd['sample'].fillna(0).astype(int)
    return dd.pivot_table(index='problem_id',columns='k',values='correct',aggfunc='first').astype(float)
Bm=load3('awq3_noedit_plain-bf8192'); Em=load3('awq3_awq3_proj_L14-26_a0.5_plain-bf8192')
print('sample columns',list(Bm.columns),list(Em.columns))
cols=list(Bm.columns)
within_B=np.mean([(Bm[i]!=Bm[j]).mean() for i,j in itertools.combinations(cols,2)])
within_E=np.mean([(Em[i]!=Em[j]).mean() for i,j in itertools.combinations(cols,2)])
across=np.mean([(Bm[i]!=Em[j]).mean() for i in cols for j in cols])
print('single-sample disagreement: within budget %.3f, within edit+budget %.3f, across %.3f'%(within_B,within_E,across))
# majority-of-3 can't be resampled within; use split: is the 47/58 churn larger than expected? compare single-sample transition counts
def trans(a,b): return int(((a==0)&(b==1)).sum()), int(((a==1)&(b==0)).sum())
print('single-sample transitions budget s0 vs budget s1:',trans(Bm[cols[0]],Bm[cols[1]]),' budget s0 vs edit+budget s0:',trans(Bm[cols[0]],Em[cols[0]]))

# ---- code cell 21
print('\n===== analysis/paper_analysis.ipynb code cell 21 =====')
import gzip, json, numpy as np, pandas as pd
recs=[json.loads(l) for l in gzip.open('data/per_problem.jsonl.gz','rt')]
runs=pd.DataFrame([r for r in recs if not r['file'].startswith('history_repair/')])
P='math500_r1-distill-qwen-1.5b_'
b=runs[runs.file==P+'awq3_noedit_plain-bf8192_s0.jsonl']; eb=b[~b.correct]
c=eb[eb.hit_cap.astype(bool)]
print('8k budget errors hitting cap:',len(c),' forced (thinking>=8192):',int((c.thinking_tokens>=8190).sum()),' self-closed:',int((c.thinking_tokens<8190).sum()))
ids200=set(runs[runs.file==P+'awq3-restoreAllrandA_noedit_plain_s0.jsonl'].problem_id)
def acc(stem):
    d=runs[(runs.file==P+stem+'_s0.jsonl')&runs.problem_id.isin(ids200)]; return round(d.correct.mean()*100,1), d.problem_id.nunique()
ck={'BF16':('bf16_noedit_plain',40.9,1.534),'GPTQ-3':('gptq3_noedit_plain',92.9,1.617),'restore 14-26':('awq3-restoreAll500L14-26_noedit_plain',63.0,1.624),
    'random set A':('awq3-restoreAllrandA_noedit_plain',63.8,1.616),'random set B':('awq3-restoreAllrandB_noedit_plain',58.2,1.615),
    'restore 1-13':('awq3-restoreAll500L1-13_noedit_plain',54.4,1.618),'draw 2':('awq3cs2full_noedit_plain',71.9,1.700),
    'draw 1':('awq3cs1full_noedit_plain',69.6,1.702),'draw 42':('awq3_noedit_plain',77.1,1.711)}
rows=[]
for k,(s,w,r) in ck.items():
    a,n=acc(s); rows.append(dict(ckpt=k,acc200=a,n=n,wiki=w,rppl=r))
T=pd.DataFrame(rows); print(T.to_string())
def spearman(x,y):
    rx=pd.Series(x).rank(); ry=pd.Series(y).rank(); return np.corrcoef(rx,ry)[0,1]
print('Spearman(acc, WikiText PPL) = %.2f ; Spearman(acc, reasoning PPL) = %.2f ; n=%d'%(spearman(T.acc200,T.wiki),spearman(T.acc200,T.rppl),len(T)))
# exact permutation p for Spearman with n=9
import itertools, math
def perm_p(x,y,obs):
    xs=np.array(pd.Series(x).rank()); ys=np.array(pd.Series(y).rank()); cnt=0; tot=0
    for p in itertools.permutations(range(len(ys))):
        r=np.corrcoef(xs,ys[list(p)])[0,1]; cnt+= abs(r)>=abs(obs)-1e-12; tot+=1
    return cnt/tot
print('perm p wiki %.3f, reasoning %.3f'%(perm_p(T.acc200,T.wiki,spearman(T.acc200,T.wiki)),perm_p(T.acc200,T.rppl,spearman(T.acc200,T.rppl))))

# ---- code cell 22
print('\n===== analysis/paper_analysis.ipynb code cell 22 =====')
import gzip, json, numpy as np, pandas as pd, itertools
from math import comb
recs=[json.loads(l) for l in gzip.open('data/per_problem.jsonl.gz','rt')]
runs=pd.DataFrame([r for r in recs if not r['file'].startswith('history_repair/')])
hist=pd.DataFrame([r for r in recs if r['file'].startswith('history_repair/')])
P='math500_r1-distill-qwen-1.5b_'
rng=np.random.default_rng(7)
def s0(stem): return runs[runs.file==P+stem+'_s0.jsonl'].set_index('problem_id').correct.astype(int)
ids200=sorted(set(runs[runs.file==P+'awq3-restoreAllrandA_noedit_plain_s0.jsonl'].problem_id))
def mcnemar(a,b):
    a,b=a.loc[ids200],b.loc[ids200]; x=int(((a==1)&(b==0)).sum()); y=int(((a==0)&(b==1)).sum()); n=x+y; k=min(x,y)
    p=min(1,2*sum(comb(n,i) for i in range(k+1))/2**n) if n else 1; return a.mean()*100,b.mean()*100,x,y,p
rA=s0('awq3-restoreAllrandA_noedit_plain')
for lab,st in [('L14-26 200-run','awq3-restoreAllL14-26_noedit_plain'),('L14-26 500-run subset','awq3-restoreAll500L14-26_noedit_plain')]:
    print('randA vs',lab, ['%.1f'%v if isinstance(v,float) else v for v in mcnemar(rA,s0(st))])
# 1) Spearman with 200-run restoration values
def sp(x,y): return np.corrcoef(pd.Series(x).rank(),pd.Series(y).rank())[0,1]
def pexact(x,y):
    rx=np.array(pd.Series(x).rank()); ry=np.array(pd.Series(y).rank()); o=abs(np.corrcoef(rx,ry)[0,1])
    c=sum(abs(np.corrcoef(rx,ry[list(p)])[0,1])>=o-1e-12 for p in itertools.permutations(range(len(ry)))); return c/np.math.factorial(len(ry)) if hasattr(np,'math') else None
import math
def pex(x,y):
    rx=np.array(pd.Series(x).rank()); ry=np.array(pd.Series(y).rank()); o=abs(np.corrcoef(rx,ry)[0,1]); c=0;t=0
    for p in itertools.permutations(range(len(ry))):
        c+= abs(np.corrcoef(rx,ry[list(p)])[0,1])>=o-1e-12; t+=1
    return c/t
T=pd.DataFrame([('BF16',40.9,1.534,86.5),('GPTQ-3',92.9,1.617,76.0),('randA',63.8,1.616,78.0),('L14-26',63.0,1.624,68.0),('randB',58.2,1.615,59.0),('L1-13',54.4,1.618,52.5),('draw2',71.9,1.700,45.0),('draw1',69.6,1.702,30.5),('draw42',77.1,1.711,30.0)],columns=['ck','wiki','rppl','acc'])
print('canonical-200 Spearman wiki %.3f p=%.3f ; rppl %.3f p=%.4f'%(sp(T.acc,T.wiki),pex(T.acc,T.wiki),sp(T.acc,T.rppl),pex(T.acc,T.rppl)))
U=T.iloc[:6]; print('excluding 3 unrestored draws (n=6): wiki %.3f p=%.3f ; rppl %.3f p=%.3f'%(sp(U.acc,U.wiki),pex(U.acc,U.wiki),sp(U.acc,U.rppl),pex(U.acc,U.rppl)))
# 2) disagreement excess bootstrap over problems
def load3(stem):
    dd=runs[runs.file.isin([P+stem+'_s0.jsonl',P+stem+'_s1k2.jsonl'])].copy()
    dd['k']=dd.file.str.endswith('_s0.jsonl').map({True:0,False:1})*10+dd['sample'].fillna(0).astype(int)
    return dd.pivot_table(index='problem_id',columns='k',values='correct',aggfunc='first').astype(float)
B=load3('awq3_noedit_plain-bf8192'); E=load3('awq3_awq3_proj_L14-26_a0.5_plain-bf8192'); cols=list(B.columns)
pairs=list(itertools.combinations(cols,2))
wB=np.mean([(B[i]!=B[j]).values for i,j in pairs],0); wE=np.mean([(E[i]!=E[j]).values for i,j in pairs],0)
ac=np.mean([(B[i]!=E[j]).values for i in cols for j in cols],0)
ex=ac-(wB+wE)/2
idx=rng.integers(0,len(ex),(10000,len(ex))); bs=ex[idx].mean(1)
print('disagreement within B %.1f within E %.1f across %.1f excess %.1f CI [%.1f, %.1f]'%(wB.mean()*100,wE.mean()*100,ac.mean()*100,ex.mean()*100,*np.percentile(bs,[2.5,97.5])*100))
# 3) subgroup interaction
awq_files=['history_repair/bf16_cont.jsonl']+[f'history_repair/bf16_cont_t8k_s{s}.jsonl' for s in (2,3,4)]
A=hist[(hist.file.isin(awq_files))&(hist.t==8192)]
hard=set(hist[hist.file.str.startswith('history_repair/bf16hist')&(hist.t==8192)].problem_id)
Pm=A.groupby(['problem_id','variant']).correct.mean().unstack()
g=Pm.index.isin(hard)
for t,r in [('dedup','rand_dedup'),('recheck','rand_recheck'),('compressed','rand_recheck')]:
    d=(Pm[t]-Pm[r]).values; e,h=d[~g],d[g]
    bi=np.array([rng.choice(e,len(e)).mean()-rng.choice(h,len(h)).mean() for _ in range(10000)])
    # permutation of group labels
    obs=e.mean()-h.mean(); allv=np.concatenate([e,h]); c=0
    for _ in range(10000):
        p=rng.permutation(allv); c+= abs(p[:len(e)].mean()-p[len(e):].mean())>=abs(obs)
    print(f'{t}: early {e.mean()*100:+.1f}, long {h.mean()*100:+.1f}, interaction {obs*100:+.1f} CI [{np.percentile(bi,2.5)*100:.1f}, {np.percentile(bi,97.5)*100:.1f}] perm p={(c+1)/10001:.4f}')
# 4) BF16 accuracy on subgroups excluding the defining trace (seed-1 samples only)
bf=runs[runs.file==P+'bf16_noedit_plain_s1k2.jsonl'].groupby('problem_id').correct.mean()
easy=sorted(set(Pm.index)-hard)
print('BF16 accuracy, seed-1 samples only: early %.1f%%, long %.1f%%'%(bf.loc[easy].mean()*100, bf.loc[sorted(hard)].mean()*100))
# which BF16 run defines subgroups? check bf16hist prefix origin is s0: 27 = BF16 s0 traces still thinking at 8k?
b0=runs[runs.file==P+'bf16_noedit_plain_s0.jsonl'].set_index('problem_id')
print('BF16 s0 thinking_tokens>8192 among 120:', int((b0.loc[sorted(Pm.index)].thinking_tokens>8192).sum()), ' overlap with 27:', len(set(b0.loc[sorted(Pm.index)][b0.loc[sorted(Pm.index)].thinking_tokens>8192].index)&hard))

# ---- code cell 23
print('\n===== analysis/paper_analysis.ipynb code cell 23 =====')
from math import comb
for x,y in [(33,13),(26,15)]:
    n=x+y;k=min(x,y); print(x,y,'p=%.4f'%min(1,2*sum(comb(n,i) for i in range(k+1))/2**n))

# ---- code cell 27
print('\n===== analysis/paper_analysis.ipynb code cell 27 =====')
import gzip, json, collections
rows=[json.loads(l) for l in gzip.open('data/per_problem.jsonl.gz','rt')]
by=collections.defaultdict(lambda: collections.defaultdict(dict))
for r in rows:
    run=r.get('run') or ''
    if r.get('sample') is not None and ('k2' in run or 'k4' in run):
        by[run][r['problem_id']][r['sample']]=r
out=[]
for run,probs in sorted(by.items()):
    pairs=same_tok=same_all=0
    for pid,s in probs.items():
        ks=sorted(s)
        for i in range(len(ks)):
            for j in range(i+1,len(ks)):
                a,b=s[ks[i]],s[ks[j]]; pairs+=1
                if a['total_tokens']==b['total_tokens']: same_tok+=1
                if a['total_tokens']==b['total_tokens'] and a['pred']==b['pred']: same_all+=1
    out.append((run[:90],len(probs),pairs,round(same_tok/pairs,3),round(same_all/pairs,3)))
for o in out: print(o)

# ---- code cell 28
print('\n===== analysis/paper_analysis.ipynb code cell 28 =====')
import gzip, json, collections
rows=[json.loads(l) for l in gzip.open('data/per_problem.jsonl.gz','rt')]
by=collections.defaultdict(lambda: collections.defaultdict(dict))
for r in rows:
    run=r.get('run') or ''
    if r.get('sample') is not None and ('k2' in run or 'k4' in run):
        by[run][r['problem_id']][r['sample']]=r
print('run | uncapped pairs | identical (tokens+thinking tokens+pred) share | correctness agree share')
for run,probs in sorted(by.items()):
    n=same=agree=0
    for pid,s in probs.items():
        ks=sorted(s)
        for i in range(len(ks)):
            for j in range(i+1,len(ks)):
                a,b=s[ks[i]],s[ks[j]]
                if a['hit_cap'] or b['hit_cap']: continue
                n+=1
                same+= (a['total_tokens']==b['total_tokens'] and a['thinking_tokens']==b['thinking_tokens'] and a['pred']==b['pred'])
                agree+= (a['correct']==b['correct'])
    if n: print(run.replace('r1-distill-qwen-1.5b_','')[:80], n, round(same/n,3), round(agree/n,3))
# seeds recorded per sample
print(collections.Counter((r['run'][-6:], r.get('seed'), r.get('sample')) for r in rows if (r.get('run') or '').endswith(('s1k2','s0k4')) and 'bf16_noedit_plain_' in r['run']))

# ---- code cell 29
print('\n===== analysis/paper_analysis.ipynb code cell 29 =====')
import gzip, json, collections, numpy as np
rows=[json.loads(l) for l in gzip.open('data/per_problem.jsonl.gz','rt')]
pref='math500_r1-distill-qwen-1.5b_'
conds={'budget':'awq3_noedit_plain-bf8192','editbudget':'awq3_awq3_proj_L14-26_a0.5_plain-bf8192'}
S={}
for c,stem in conds.items():
    d=collections.defaultdict(dict)
    for r in rows:
        if r.get('run')==pref+stem+'_s0': d[r['problem_id']]['s0']=r['correct']
        if r.get('run')==pref+stem+'_s1k2': d[r['problem_id']]['s1_%d'%r['sample']]=r['correct']
    S[c]={p:v for p,v in d.items() if len(v)==3}
pids=sorted(set(S['budget'])&set(S['editbudget'])); print('problems',len(pids))
def dis(a,b): return np.array([S[a[0]][p][a[1]]!=S[b[0]][p][b[1]] for p in pids],float)
# original definition: all pairs
allw=lambda c:[(c,x),(c,y)] 
ks=['s0','s1_0','s1_1']
import itertools
def mean_pairs(pairs): return np.mean([dis(*q) for q in pairs],axis=0)
w_all=lambda c:[((c,a),(c,b)) for a,b in itertools.combinations(ks,2)]
acr_all=[(('budget',a),('editbudget',b)) for a in ks for b in ks]
w_x=lambda c:[((c,'s0'),(c,'s1_0')),((c,'s0'),(c,'s1_1'))]
acr_x=[(('budget','s0'),('editbudget','s1_0')),(('budget','s0'),('editbudget','s1_1')),(('budget','s1_0'),('editbudget','s0')),(('budget','s1_1'),('editbudget','s0'))]
same_seed=[dis(('budget','s1_0'),('budget','s1_1')).mean(),dis(('editbudget','s1_0'),('editbudget','s1_1')).mean()]
print('same-seed pair disagreement budget, edit+budget:',np.round(same_seed,3))
rng=np.random.default_rng(0)
for name,wb,we,ac in [('all pairs (as reported)',w_all('budget'),w_all('editbudget'),acr_all),('cross-seed pairs only',w_x('budget'),w_x('editbudget'),acr_x)]:
    a,b,c=mean_pairs(wb),mean_pairs(we),mean_pairs(ac)
    ex=c-(a+b)/2
    bs=[ex[rng.integers(0,len(ex),len(ex))].mean() for _ in range(10000)]
    print(name,'within budget %.3f within edit+budget %.3f across %.3f excess %.3f CI [%.3f, %.3f]'%(a.mean(),b.mean(),c.mean(),ex.mean(),*np.percentile(bs,[2.5,97.5])))

# ---- seed-weighting sensitivity (added in revision; see paper Section 5.2)
print('\n===== seed-weighting sensitivity of the main comparison =====')
import gzip, json, collections
import numpy as np
_rows = [json.loads(l) for l in gzip.open('data/per_problem.jsonl.gz', 'rt')]
_pref = 'math500_r1-distill-qwen-1.5b_'
_conds = {'none': 'awq3_noedit_plain', 'budget': 'awq3_noedit_plain-bf8192', 'edit': 'awq3_awq3_proj_L14-26_a0.5_plain',
          'editbudget': 'awq3_awq3_proj_L14-26_a0.5_plain-bf8192', 'penalty': 'awq3_noedit_mp3',
          'bf16': 'bf16_noedit_plain', 'bf16_budget': 'bf16_noedit_plain-bf8192', 'bf16_edit': 'bf16_bf16_proj_L14-26_a0.5_plain'}
_D = {}
for c, stem in _conds.items():
    d = collections.defaultdict(dict)
    for r in _rows:
        if r.get('run') == _pref + stem + '_s0':
            d[r['problem_id']]['s0'] = (r['correct'], r['total_tokens'])
        if r.get('run') == _pref + stem + '_s1k2':
            d[r['problem_id']]['s1_%d' % r['sample']] = (r['correct'], r['total_tokens'])
    _D[c] = {p: v for p, v in d.items() if len(v) == 3}
_pids = sorted(set.intersection(*[set(v) for v in _D.values()]))
def _arr(c, k, i): return np.array([_D[c][p][k][i] for p in _pids], float)
_W = {'nominal (1/3 each)': lambda c, i: (_arr(c, 's0', i) + _arr(c, 's1_0', i) + _arr(c, 's1_1', i)) / 3,
      'equal-seed (seed 0: 1/2, seed-1 copies: 1/4 each)': lambda c, i: 0.5 * _arr(c, 's0', i) + 0.25 * (_arr(c, 's1_0', i) + _arr(c, 's1_1', i)),
      'one copy per seed (seed 0, first seed-1 copy)': lambda c, i: 0.5 * (_arr(c, 's0', i) + _arr(c, 's1_0', i)),
      'one copy per seed (seed 0, second seed-1 copy)': lambda c, i: 0.5 * (_arr(c, 's0', i) + _arr(c, 's1_1', i))}
_rng = np.random.default_rng(0); _n = len(_pids); _idx = _rng.integers(0, _n, (10000, _n))
for name, f in _W.items():
    acc = {c: f(c, 0) * 100 for c in _conds}; tok = {c: f(c, 1) for c in _conds}
    d = acc['editbudget'] - acc['budget']; bs = d[_idx].mean(1)
    R = {c: (acc[c].mean() - acc['none'].mean()) / (acc['bf16'].mean() - acc['none'].mean()) for c in ('budget', 'edit', 'editbudget', 'penalty')}
    S = {c: 1 - tok[c].mean() / tok['none'].mean() for c in ('budget', 'edit', 'editbudget', 'penalty')}
    print(name, '| accuracy', {c: round(acc[c].mean(), 1) for c in _conds},
          '| edit+budget minus budget %.3f, bootstrap 90%% CI [%.3f, %.3f]' % (d.mean(), *np.percentile(bs, [5, 95])),
          '| R', {k: round(v, 3) for k, v in R.items()}, '| S', {k: round(v, 3) for k, v in S.items()})
_maj = lambda c: {p: sum(_D[c][p][k][0] for k in ('s0', 's1_0', 's1_1')) >= 2 for p in _pids}
_mb, _me = _maj('budget'), _maj('editbudget')
_ch = [p for p in _pids if _mb[p] != _me[p]]
_pair = lambda c, p: _D[c][p]['s1_0'][0] == _D[c][p]['s1_1'][0] and _D[c][p]['s1_0'][0] != _D[c][p]['s0'][0]
print('majority changes', len(_ch), '; seed-1 pair outvotes seed 0 in at least one condition:', sum(1 for p in _ch if _pair('budget', p) or _pair('editbudget', p)))
_eb = lambda c: {p: 0.5 * _D[c][p]['s0'][0] + 0.25 * (_D[c][p]['s1_0'][0] + _D[c][p]['s1_1'][0]) for p in _pids}
_b1, _e1 = _eb('budget'), _eb('editbudget')
print('equal-seed transitions: to solved', sum(1 for p in _pids if _b1[p] < 0.5 < _e1[p]), ', to unsolved', sum(1 for p in _pids if _e1[p] < 0.5 < _b1[p]),
      ', problems with a tied score in either condition', sum(1 for p in _pids if _b1[p] == 0.5 or _e1[p] == 0.5))
