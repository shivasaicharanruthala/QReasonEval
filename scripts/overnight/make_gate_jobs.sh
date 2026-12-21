#!/bin/bash
# Gated edit (Dec 16): the plain edit costs 2-4 points on checkpoints that don't overthink (BF16, GPTQ,
# AWQ 4-bit). Gate: no edit for the first 8192 tokens; only traces still thinking then continue with it.
# T=8192 fixed in advance (BF16 median trace is 2.7k tokens). MATH-500, one GPU job at a time.
R=/workspace/wsp-audit; C=/workspace/ckpt; E=/workspace/edits
PY='$( [ -x /root/venv/bin/python ] && echo /root/venv/bin/python || echo /workspace/venvs/main/bin/python )'
EV="$PY $R/scripts/run_eval.py --model r1-distill-qwen-1.5b --dtype bfloat16 --gpu-mem 0.88 --dataset math500"
declare -A CK=([awq3]=$C/r1d-1.5b-awq-w3g128 [gptq3]=$C/r1d-1.5b-gptq-w3g128 [awq4]=$C/r1d-1.5b-awq-w4g128 [gptq4]=$C/r1d-1.5b-gptq-w4g128 [bf16]=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
{
echo -e "wait_pA\t-\tmain\tuntil grep -q 'worker finished' /workspace/queue_phaseA/status.log; do sleep 60; done"
for t in awq3 bf16 gptq3 gptq4 awq4; do
  echo -e "g_${t}\t-\tmain\t$EV --model-path ${CK[$t]} --tag $t --lora $E/${t}_proj_L14-26_a0.5 --lora-after 8192"
done
} > jobs_gate.tsv
