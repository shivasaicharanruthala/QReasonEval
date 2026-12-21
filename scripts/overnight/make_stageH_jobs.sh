#!/bin/bash
# Stage H (Dec 19, 10 AM): follow-ups to Stage G. Two GPUs, one job file each, shared state folder (cross-file deps).
#  H0 (GPU 0): Qwen3-1.7B edit: AWQ-3 checkpoint (volume), 100 math_train traces at an 8k cap, marker direction,
#      rank-1 projection adapter (layers 14-26, alpha 0.5, as for the 1.5B), MATH-500 with the edit.
#  H1 (GPU 1): valid layer restoration (whole decoder layers incl. norms, so AWQ's folded scales stay consistent):
#      layers 14-26 vs 1-13 on the first 200 MATH-500 problems; then Qwen3 AWQ-3 with the marker penalty (lambda 3)
#      and with the 8k budget + 4k answer allowance.
R=/workspace/wsp-audit; C=/workspace/ckpt; E=/workspace/edits; L=/root/ckpt
BF=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B; Q3=Qwen/Qwen3-1.7B; QC=$C/qwen3-1.7b-awq-w3g128
PY=/root/venv/bin/python
EVQ="$PY $R/scripts/run_eval.py --dtype bfloat16 --gpu-mem 0.88 --model qwen3-1.7b"
EV15="$PY $R/scripts/run_eval.py --dtype bfloat16 --gpu-mem 0.88 --model r1-distill-qwen-1.5b --dataset math500 --n 200"
{
echo -e "h_q3quant\t-\tqrm\tpython $R/scripts/overnight/patch_qrm_qwen3.py /workspace/qrm /root/qrm3 && cd /root/qrm3 && python -m methods.awq.run_awq --model $Q3 --w_bits 3 --w_groupsize 128 --w_asym --save_qmodel_path $QC"
echo -e "h_q3sweep\th_q3quant\tmain\t$EVQ --model-path $QC --dataset math_train --n 100 --max-new-tokens 8192 --tag awq3-sweep"
echo -e "h_q3dirs\th_q3sweep\tmain\t$PY $R/scripts/build_edit.py directions --model qwen3-1.7b --model-path $QC --traces $R/results/math_train_qwen3-1.7b_awq3-sweep_noedit_plain_s0.jsonl --out $E/dirs_q3awq3_marker.pt"
echo -e "h_q3ad\th_q3dirs\tmain\t$PY $R/scripts/build_edit.py adapter --base $QC --dirs $E/dirs_q3awq3_marker.pt --layers 14-26 --alpha 0.5 --out $E/q3awq3_proj_L14-26_a0.5"
echo -e "h_q3edit\th_q3ad\tmain\t$EVQ --model-path $QC --dataset math500 --tag awq3 --lora $E/q3awq3_proj_L14-26_a0.5"
} > scripts/overnight/jobs_stageH0.tsv
{
for LY in 14-26 1-13; do
  echo -e "h_rsall_build_$LY\t-\tmain\tmkdir -p $L && $PY $R/scripts/restore_layers.py --qckpt $C/r1d-1.5b-awq-w3g128 --bf16 $BF --layers $LY --modules all --out $L/awq3-restoreAll-L$LY"
  echo -e "h_rsall_eval_$LY\th_rsall_build_$LY\tmain\t$EV15 --model-path $L/awq3-restoreAll-L$LY --tag awq3-restoreAllL$LY"
done
echo -e "h_q3mp3\th_q3quant\tmain\t$EVQ --model-path $QC --dataset math500 --tag awq3 --marker-penalty 3"
echo -e "h_q3b8k_a4k\th_q3quant\tmain\t$EVQ --model-path $QC --dataset math500 --tag awq3 --think-budget 8192 --answer-tokens 4096"
} > scripts/overnight/jobs_stageH1.tsv
