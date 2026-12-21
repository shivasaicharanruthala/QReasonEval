#!/bin/bash
# Stage F2 (Dec 18): AWQ-3 severity depends on the calibration draw (first 100 MATH-500: seed 42 32%, seed 1 30%,
# seed 2 55%). Do the fixes rank the same on a milder and a harsher draw? Edit adapters are rebuilt for each
# checkpoint from the same direction file (the LoRA factor A = u^T W depends on the weights). Then the rest of
# Stage F, which this file takes over (those jobs are locked in queueF).
R=/workspace/wsp-audit; E=/workspace/edits; L=/root/ckpt
PY='$( [ -x /root/venv/bin/python ] && echo /root/venv/bin/python || echo /workspace/venvs/main/bin/python )'
EV="$PY $R/scripts/run_eval.py --model r1-distill-qwen-1.5b --dtype bfloat16 --gpu-mem 0.88 --dataset math500 --n 100"
{
for cs in 1 2; do
  CK=$L/r1d-1.5b-awq-w3g128-cs$cs; AD=/root/edits/awq3cs${cs}_proj_L14-26_a0.5
  echo -e "ad_cs$cs\t-\tmain\tmkdir -p /root/edits && $PY $R/scripts/build_edit.py adapter --base $CK --dirs $E/dirs_awq3_marker.pt --layers 14-26 --alpha 0.5 --out $AD"
  echo -e "cs${cs}_b8k\t-\tmain\t$EV --model-path $CK --tag awq3cs$cs --think-budget 8192"
  echo -e "cs${cs}_edit\tad_cs$cs\tmain\t$EV --model-path $CK --tag awq3cs$cs --lora $AD"
  echo -e "cs${cs}_mp3\t-\tmain\t$EV --model-path $CK --tag awq3cs$cs --marker-penalty 3"
done
grep -P "^(g_bf16_b8k|ms_|bc_)" scripts/overnight/jobs_stageF.tsv
} > scripts/overnight/jobs_stageF2.tsv
