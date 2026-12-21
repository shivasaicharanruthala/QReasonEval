#!/bin/bash
# Stage 3 (Dec 15): best dev edit (layers 14-26, alpha 0.5; directions from AWQ 3-bit traces on MATH
# train 0-99) applied to every checkpoint, each adapter built on that checkpoint's own weights,
# then full MATH-500. One GPU job at a time.
R=/workspace/wsp-audit; C=/workspace/ckpt; E=/workspace/edits; D=$E/dirs_awq3_marker.pt
PY='$( [ -x /root/venv/bin/python ] && echo /root/venv/bin/python || echo /workspace/venvs/main/bin/python )'
EV="$PY $R/scripts/run_eval.py --model r1-distill-qwen-1.5b --dtype bfloat16 --gpu-mem 0.88"
EDIT=proj_L14-26_a0.5
declare -A CK=([awq3]=$C/r1d-1.5b-awq-w3g128 [gptq3]=$C/r1d-1.5b-gptq-w3g128 [awq4]=$C/r1d-1.5b-awq-w4g128 [gptq4]=$C/r1d-1.5b-gptq-w4g128 [bf16]=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
{
echo -e "dev_mp3\t-\tmain\t$EV --model-path $C/r1d-1.5b-awq-w3g128 --dataset math_train --offset 100 --n 100 --tag awq3-dev --marker-penalty 3"
for t in awq3 gptq3 awq4 gptq4 bf16; do
  echo -e "ad_$t\t-\tmain\t[ -f $E/${t}_$EDIT/adapter_config.json ] || $PY $R/scripts/build_edit.py adapter --base ${CK[$t]} --dirs $D --layers 14-26 --alpha 0.5 --out $E/${t}_$EDIT"
  echo -e "f_${t}_edit\tad_$t\tmain\t$EV --model-path ${CK[$t]} --dataset math500 --tag $t --lora $E/${t}_$EDIT"
done
} > jobs_stage3.tsv
