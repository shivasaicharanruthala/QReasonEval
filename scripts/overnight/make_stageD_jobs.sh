#!/bin/bash
# Stage D (Dec 16): (1) mechanism: is quantization weakening a stop signal the healthy model already has?
# (2) loop-triggered edit: the edit switches on only once the thinking loops. Runs after Stage C.
R=/workspace/wsp-audit; C=/workspace/ckpt; E=/workspace/edits; RES=$R/results
PY='$( [ -x /root/venv/bin/python ] && echo /root/venv/bin/python || echo /workspace/venvs/main/bin/python )'
EV="$PY $R/scripts/run_eval.py --model r1-distill-qwen-1.5b --dtype bfloat16 --gpu-mem 0.88"
BF=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
declare -A CK=([awq3]=$C/r1d-1.5b-awq-w3g128 [gptq3]=$C/r1d-1.5b-gptq-w3g128 [bf16]=$BF)
SS="$PY $R/scripts/stop_signal.py --dirs $E/dirs_awq3_marker.pt --n 120 --max-tokens 12000 \
 --model bf16=$BF --model bf16+edit=$BF --model awq3=${CK[awq3]} --model awq3+edit=${CK[awq3]} --model gptq3=${CK[gptq3]}"
# Loop-detector settings picked on MATH-train traces (results/loop_calibration.json), false alarms <= 1%:
#  stop: conservative (never before 8k tokens; catches 100% of runaways) - a false alarm cuts reasoning off
#  edit: early (fires at ~5k tokens median; 99.75% of runaways) - a false alarm only switches the edit on
LSTOP="--loop-tcr 0.2 --loop-rep 1 --loop-min-tokens 8000"
LEDIT="--loop-tcr 0.12 --loop-rep 1 --loop-min-tokens 1000"
j() { echo -e "$1\t-\tmain\t$2"; }
{
j ss_awq3traces "$SS --traces $RES/math500_r1-distill-qwen-1.5b_awq3_noedit_plain_s0.jsonl --out $RES/stop_signal_awq3traces.json"
j ss_bf16traces "$SS --traces $RES/math500_r1-distill-qwen-1.5b_bf16_noedit_plain_s0.jsonl --out $RES/stop_signal_bf16traces.json"
j ls2_m_awq3 "$EV --model-path ${CK[awq3]} --tag awq3 --dataset math500 --loop-stop $LSTOP"
j ls2_a_bf16 "$EV --model-path $BF --tag bf16 --dataset aime --samples 4 --loop-stop $LSTOP"
j ls2_a_awq3 "$EV --model-path ${CK[awq3]} --tag awq3 --dataset aime --samples 4 --loop-stop $LSTOP"
for t in awq3 gptq3 bf16; do
  j le_m_$t "$EV --model-path ${CK[$t]} --tag $t --dataset math500 --lora $E/${t}_proj_L14-26_a0.5 --loop-edit $LEDIT"
done
for t in awq3 bf16; do
  j le_a_$t "$EV --model-path ${CK[$t]} --tag $t --dataset aime --samples 4 --lora $E/${t}_proj_L14-26_a0.5 --loop-edit $LEDIT"
done
j ls2_m_bf16 "$EV --model-path $BF --tag bf16 --dataset math500 --loop-stop $LSTOP"
# GSM8K jobs moved here from Stage C (Dec 17) so the mechanism results are not held up behind them
j g_awq3_edit "$EV --model-path ${CK[awq3]} --tag awq3 --dataset gsm8k --lora $E/awq3_proj_L14-26_a0.5"
for t in gptq3 bf16; do
  j g_${t}_none "$EV --model-path ${CK[$t]} --tag $t --dataset gsm8k"
  j g_${t}_edit "$EV --model-path ${CK[$t]} --tag $t --dataset gsm8k --lora $E/${t}_proj_L14-26_a0.5"
done
} > scripts/overnight/jobs_stageD.tsv
