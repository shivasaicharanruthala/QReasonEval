#!/bin/bash
# Replaces jobs_gate.tsv (Dec 16, after Phase A showed budget forcing at 3k tokens ties the edit on AWQ3:
# 63.8% vs 64.8%, p=0.69). Head-to-head at matched thresholds, on overthinking and healthy checkpoints:
#   gated edit (LoRA on after 8192 tokens)  vs  budget forcing at 8192  vs  budget forcing at 3000
# plus a proper null control: shuffled labels with balanced per-trace counts (dev set).
R=/workspace/wsp-audit; C=/workspace/ckpt; E=/workspace/edits; A3=$C/r1d-1.5b-awq-w3g128
PY='$( [ -x /root/venv/bin/python ] && echo /root/venv/bin/python || echo /workspace/venvs/main/bin/python )'
EV="$PY $R/scripts/run_eval.py --model r1-distill-qwen-1.5b --dtype bfloat16 --gpu-mem 0.88 --dataset math500"
BE="$PY $R/scripts/build_edit.py"
declare -A CK=([awq3]=$A3 [gptq3]=$C/r1d-1.5b-gptq-w3g128 [bf16]=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
{
echo -e "wait_pA\t-\tmain\tuntil grep -q 'worker finished' /workspace/queue_phaseA/status.log; do sleep 60; done"
echo -e "g_awq3\t-\tmain\t$EV --model-path $A3 --tag awq3 --lora $E/awq3_proj_L14-26_a0.5 --lora-after 8192"
echo -e "b8k_awq3\t-\tmain\t$EV --model-path $A3 --tag awq3 --think-budget 8192"
for t in bf16 gptq3; do
  echo -e "g_$t\t-\tmain\t$EV --model-path ${CK[$t]} --tag $t --lora $E/${t}_proj_L14-26_a0.5 --lora-after 8192"
  echo -e "b3k_$t\t-\tmain\t$EV --model-path ${CK[$t]} --tag $t --think-budget 3000"
  echo -e "b8k_$t\t-\tmain\t$EV --model-path ${CK[$t]} --tag $t --think-budget 8192"
done
echo -e "dirs_shufb\t-\tmain\t$BE directions --model-path $A3 --traces $R/results/math_train_r1-distill-qwen-1.5b_awq3-sweep_noedit_plain_s0.jsonl --shuffle-labels --out $E/dirs_awq3_shuffled_bal.pt"
echo -e "ad_shufb\tdirs_shufb\tmain\t$BE adapter --base $A3 --dirs $E/dirs_awq3_shuffled_bal.pt --layers 14-26 --alpha 0.5 --out $E/awq3_shufbal_L14-26_a0.5"
echo -e "dev_shufb\tad_shufb\tmain\t$PY $R/scripts/run_eval.py --model r1-distill-qwen-1.5b --dtype bfloat16 --gpu-mem 0.88 --model-path $A3 --dataset math_train --offset 100 --n 100 --tag awq3-dev --lora $E/awq3_shufbal_L14-26_a0.5"
} > jobs_gate2.tsv
