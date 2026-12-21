#!/bin/bash
# Stage 2 (Dec 15): choose the projection edit on a held-out dev set (MATH train problems 100-199;
# directions came from problems 0-99, as did the λ choice). One GPU job at a time (--gpu-mem 0.88).
# Writes jobs_edit.tsv for worker.py. env "main" here means the venv below.
R=/workspace/wsp-audit; C=/workspace/ckpt; E=/workspace/edits
PY='$( [ -x /root/venv/bin/python ] && echo /root/venv/bin/python || echo /workspace/venvs/main/bin/python )'
EV="$PY $R/scripts/run_eval.py --model r1-distill-qwen-1.5b --dtype bfloat16 --gpu-mem 0.88 --model-path $C/r1d-1.5b-awq-w3g128 --dataset math_train --offset 100 --n 100 --tag awq3-dev"
{
echo -e "dev_plain\t-\tmain\t$EV"
echo -e "dev_mp3\t-\tmain\t$EV --marker-penalty 3"
for L in 14-26 9-18 0-26; do for A in 1 0.5; do
  echo -e "dev_L${L}_a${A}\t-\tmain\t$EV --lora $E/awq3_proj_L${L}_a${A}"
done; done
} > jobs_edit.tsv
