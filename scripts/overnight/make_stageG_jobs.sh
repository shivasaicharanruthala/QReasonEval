#!/bin/bash
# Stage G (Dec 19): reviewer checks, two GPUs, one queue each.
#  G0 (GPU 0, 1.5B): equivalence tests; cross-precision prefix switching (recoverability); AIME with a 4k answer
#      allowance (the 2k one cut off ~21% of forced answers); selective BF16 restoration of the edit layers vs a
#      same-size control.
#  G1 (GPU 1): 7B on the full MATH-500 (was first 100 only); then Qwen3-1.7B (second family): does AWQ-3 overthink?
# Big checkpoints go to the pod's local disk (/root/ckpt), not the 100 GB volume. HF cache: /workspace/hf (set at launch).
R=/workspace/wsp-audit; C=/workspace/ckpt; E=/workspace/edits; L=/root/ckpt
BF=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
PY='$( [ -x /root/venv/bin/python ] && echo /root/venv/bin/python || echo /workspace/venvs/main/bin/python )'
EV="$PY $R/scripts/run_eval.py --dtype bfloat16 --gpu-mem 0.88"
RES=$R/results
SRC="--source awq3=$RES/math500_r1-distill-qwen-1.5b_awq3_noedit_plain_s0.jsonl --source bf16=$RES/math500_r1-distill-qwen-1.5b_bf16_noedit_plain_s0.jsonl"
A4="--model r1-distill-qwen-1.5b --dataset aime --samples 4 --think-budget 8192 --answer-tokens 4096"
{
echo -e "tost\t-\tmain\tcd $R && $PY scripts/tost.py --results results --out results/analysis/tost.json"
echo -e "ps_bf16\t-\tmain\tcd $R && $PY scripts/prefix_switch.py --cont-path $BF --cont-tag bf16 $SRC"
echo -e "ps_awq3\t-\tmain\tcd $R && $PY scripts/prefix_switch.py --cont-path $C/r1d-1.5b-awq-w3g128 --cont-tag awq3 $SRC"
echo -e "a4_awq3\t-\tmain\t$EV $A4 --model-path $C/r1d-1.5b-awq-w3g128 --tag awq3"
echo -e "a4_bf16\t-\tmain\t$EV $A4 --model-path $BF --tag bf16"
echo -e "a4_awq3_edit\t-\tmain\t$EV $A4 --model-path $C/r1d-1.5b-awq-w3g128 --tag awq3 --lora $E/awq3_proj_L14-26_a0.5"
echo -e "a4_gptq3\t-\tmain\t$EV $A4 --model-path $C/r1d-1.5b-gptq-w3g128 --tag gptq3"
for LY in 14-26 1-13; do
  echo -e "rs_build_$LY\t-\tmain\tmkdir -p $L && $PY $R/scripts/restore_layers.py --qckpt $C/r1d-1.5b-awq-w3g128 --bf16 $BF --layers $LY --out $L/awq3-restore-L$LY"
  echo -e "rs_eval_$LY\trs_build_$LY\tmain\t$EV --model r1-distill-qwen-1.5b --dataset math500 --n 200 --model-path $L/awq3-restore-L$LY --tag awq3-restoreL$LY"
done
} > scripts/overnight/jobs_stageG0.tsv

B7=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
EV7="$EV --model r1-distill-qwen-7b --gpu-mem 0.92 --dataset math500"
Q3=Qwen/Qwen3-1.7B
EVQ="$EV --model qwen3-1.7b --dataset math500"
{
# The 7B AWQ-3 checkpoint is being made by a job started from an earlier version of this file (pid given as
# AWQ_PID); wait for it. Tags end in "full" so these runs don't collide with the first-100 runs of the same name.
echo -e "a7_wait\t-\tmain\twhile kill -0 ${AWQ_PID:-0} 2>/dev/null; do sleep 30; done; test -f $L/r1d-7b-awq-w3g128/config.json"
echo -e "f7full_bf16_none\ta7_wait\tmain\t$EV7 --model-path $B7 --tag bf16full"
echo -e "f7full_awq3_none\ta7_wait\tmain\t$EV7 --model-path $L/r1d-7b-awq-w3g128 --tag awq3full"
echo -e "f7full_awq3_b8k\ta7_wait\tmain\t$EV7 --model-path $L/r1d-7b-awq-w3g128 --tag awq3full --think-budget 8192"
echo -e "awqq3\ta7_wait\tqrm\tmkdir -p $L && python $R/scripts/overnight/patch_qrm_qwen3.py /workspace/qrm /root/qrm3 && cd /root/qrm3 && python -m methods.awq.run_awq --model $Q3 --w_bits 3 --w_groupsize 128 --w_asym --save_qmodel_path $L/qwen3-1.7b-awq-w3g128"
echo -e "q3_bf16_none\ta7_wait\tmain\t$EVQ --model-path $Q3 --tag bf16"
echo -e "q3_awq3_none\tawqq3\tmain\t$EVQ --model-path $L/qwen3-1.7b-awq-w3g128 --tag awq3"
echo -e "q3_awq3_b8k\tawqq3\tmain\t$EVQ --model-path $L/qwen3-1.7b-awq-w3g128 --tag awq3 --think-budget 8192"
echo -e "f7full_bf16_b8k\ta7_wait\tmain\t$EV7 --model-path $B7 --tag bf16full --think-budget 8192"
} > scripts/overnight/jobs_stageG1.tsv
