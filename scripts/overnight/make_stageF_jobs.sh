#!/bin/bash
# Stage F (Dec 18): close the three review gaps.
#  1. re-grade under a lenient answer rule (reconcile AWQ-3 27.8% with Lotfi et al.'s 47.0%) - CPU only
#  2. GSM8K with the 8k budget (the matched-budget baseline was missing there)
#  3. two more samples per problem (seed 1, k=2) on the core MATH-500 cells -> 3 samples with the s0 runs
#  4. budget curve on MATH-500 (2k/4k/6k/12k/16k; 3k and 8k exist) for AWQ-3 and BF16
# One GPU job at a time; fast jobs first, the slow no-fix cells last.
R=/workspace/wsp-audit; C=/workspace/ckpt; E=/workspace/edits; RES=$R/results
PY='$( [ -x /root/venv/bin/python ] && echo /root/venv/bin/python || echo /workspace/venvs/main/bin/python )'
EV="$PY $R/scripts/run_eval.py --model r1-distill-qwen-1.5b --dtype bfloat16 --gpu-mem 0.88"
BF=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
declare -A CK=([awq3]=$C/r1d-1.5b-awq-w3g128 [gptq3]=$C/r1d-1.5b-gptq-w3g128 [bf16]=$BF)
M="--dataset math500 --seed 1 --samples 2"
j() { echo -e "$1\t-\tmain\t$2"; }
{
P=$RES/math500_r1-distill-qwen-1.5b
j regrade "$PY $R/scripts/regrade_lenient.py ${P}_awq3_noedit_plain_s0.jsonl ${P}_gptq3_noedit_plain_s0.jsonl ${P}_bf16_noedit_plain_s0.jsonl ${P}_awq4_noedit_plain_s0.jsonl ${P}_gptq4_noedit_plain_s0.jsonl ${P}_awq3_noedit_plain-bf8192_s0.jsonl ${P}_awq3_awq3_proj_L14-26_a0.5_plain_s0.jsonl ${P}_awq3_noedit_mp3_s0.jsonl --out $RES/regrade_lenient.json"
# Calibration sensitivity (Dec 18): our AWQ-3 1.5B scores 27.8% vs Lotfi et al.'s 47.0% with the same settings,
# and lenient grading does not explain it (28.6%). Re-quantize with two other calibration samples (the qrm
# clone's calib_data.py reads CALIB_SEED; default 42 = our existing checkpoint) and test the first 100 problems.
L=/root/ckpt
for cs in 1 2; do
  echo -e "awq3_cs$cs\t-\tqrm\tmkdir -p $L && cd /workspace/qrm && CALIB_SEED=$cs python -m methods.awq.run_awq --model $BF --w_bits 3 --w_groupsize 128 --w_asym --save_qmodel_path $L/r1d-1.5b-awq-w3g128-cs$cs"
  echo -e "e_awq3_cs$cs\tawq3_cs$cs\tmain\t$EV --model-path $L/r1d-1.5b-awq-w3g128-cs$cs --tag awq3cs$cs --dataset math500 --n 100"
done
for t in awq3 gptq3 bf16; do j g_${t}_b8k "$EV --model-path ${CK[$t]} --tag $t --dataset gsm8k --think-budget 8192"; done
j ms_awq3_b8k "$EV --model-path ${CK[awq3]} --tag awq3 $M --think-budget 8192"
j ms_awq3_eb8k "$EV --model-path ${CK[awq3]} --tag awq3 $M --lora $E/awq3_proj_L14-26_a0.5 --think-budget 8192"
j ms_bf16_b8k "$EV --model-path $BF --tag bf16 $M --think-budget 8192"
j ms_awq3_edit "$EV --model-path ${CK[awq3]} --tag awq3 $M --lora $E/awq3_proj_L14-26_a0.5"
j ms_bf16_edit "$EV --model-path $BF --tag bf16 $M --lora $E/bf16_proj_L14-26_a0.5"
j ms_bf16_none "$EV --model-path $BF --tag bf16 $M"
for b in 2048 4096 6144 12288 16384; do
  for t in awq3 bf16; do j bc_${t}_$b "$EV --model-path ${CK[$t]} --tag $t --dataset math500 --think-budget $b"; done
done
j ms_awq3_mp3 "$EV --model-path ${CK[awq3]} --tag awq3 $M --marker-penalty 3"
j ms_awq3_none "$EV --model-path ${CK[awq3]} --tag awq3 $M"
} > scripts/overnight/jobs_stageF.tsv
