#!/bin/bash
# Prior-work baselines (Dec 16), after the matched head-to-head (jobs_gate2.tsv):
#  - RATIO-lite (Bao et al. 2609.39801): token-specific penalties, TSPD as in their code; selection
#    approximated (see scripts/ratio_lite.py). Calibrated on BF16 MATH-train traces (problems 0-99).
#  - probe-based early stopping (answer agreement every 1024 thinking tokens).
# MATH-500 on awq3, gptq3, bf16. One GPU job at a time.
R=/workspace/wsp-audit; C=/workspace/ckpt; E=/workspace/edits
PY='$( [ -x /root/venv/bin/python ] && echo /root/venv/bin/python || echo /workspace/venvs/main/bin/python )'
EV="$PY $R/scripts/run_eval.py --model r1-distill-qwen-1.5b --dtype bfloat16 --gpu-mem 0.88 --dataset math500"
declare -A CK=([awq3]=$C/r1d-1.5b-awq-w3g128 [gptq3]=$C/r1d-1.5b-gptq-w3g128 [bf16]=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
{
echo -e "wait_gate2\t-\tmain\tuntil grep -q 'worker finished' /workspace/queue_gate2/status.log; do sleep 60; done"
echo -e "ratio_calib\t-\tmain\t[ -f $E/ratio_lite/token_bias_map.json ] || $PY $R/scripts/ratio_lite.py --bf16 ${CK[bf16]} --awq ${CK[awq3]} --gptq ${CK[gptq3]} --traces $R/results/math_train_r1-distill-qwen-1.5b_bf16-sweep_noedit_plain_s0.jsonl --lexicon /workspace/ratio/configs/selection/table10_lexicon.json --out $E/ratio_lite"
for t in awq3 gptq3 bf16; do
  echo -e "r_$t\tratio_calib\tmain\t$EV --model-path ${CK[$t]} --tag $t --bias-map $E/ratio_lite/token_bias_map.json"
  echo -e "p_$t\t-\tmain\t$EV --model-path ${CK[$t]} --tag $t --probe-every 1024"
done
} > jobs_baselines.tsv
