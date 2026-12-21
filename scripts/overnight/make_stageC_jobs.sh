#!/bin/bash
# Stage C (Dec 16): does the "8k budget is nearly free" headline survive long-reasoning problems, and does an
# adaptive rule (stop when the thinking loops) beat a fixed cap?
#  - AIME 2024+2025 (60 problems x 4 samples): none / budget 8k / budget 16k / loop-stop / edit+8k / penalty
#  - MATH-500 loop-stop on awq3, gptq3, bf16
#  - GSM8K (1,319) none / edit / loop-stop on awq3, gptq3, bf16 (healthy-cost check on easy problems)
# One GPU job at a time; ordered by how much each run can change the paper's headline.
R=/workspace/wsp-audit; C=/workspace/ckpt; E=/workspace/edits
PY='$( [ -x /root/venv/bin/python ] && echo /root/venv/bin/python || echo /workspace/venvs/main/bin/python )'
EV="$PY $R/scripts/run_eval.py --model r1-distill-qwen-1.5b --dtype bfloat16 --gpu-mem 0.88"
declare -A CK=([awq3]=$C/r1d-1.5b-awq-w3g128 [gptq3]=$C/r1d-1.5b-gptq-w3g128 [bf16]=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
A="--dataset aime --samples 4"
j() { echo -e "$1\t-\tmain\t$EV --model-path ${CK[$2]} --tag $2 $3"; }
{
j a_bf16_none bf16 "$A"
j a_bf16_b8k bf16 "$A --think-budget 8192"
j a_awq3_b8k awq3 "$A --think-budget 8192"
j a_awq3_none awq3 "$A"
j a_gptq3_none gptq3 "$A"
j a_gptq3_b8k gptq3 "$A --think-budget 8192"
j a_bf16_loop bf16 "$A --loop-stop"
j a_awq3_loop awq3 "$A --loop-stop"
j a_gptq3_loop gptq3 "$A --loop-stop"
j m_awq3_loop awq3 "--dataset math500 --loop-stop"
j m_gptq3_loop gptq3 "--dataset math500 --loop-stop"
j m_bf16_loop bf16 "--dataset math500 --loop-stop"
j a_awq3_eb8k awq3 "$A --lora $E/awq3_proj_L14-26_a0.5 --think-budget 8192"
j a_bf16_b16k bf16 "$A --think-budget 16384"
j a_awq3_b16k awq3 "$A --think-budget 16384"
j a_awq3_mp3 awq3 "$A --marker-penalty 3"
for t in awq3 gptq3 bf16; do
  j g_${t}_none $t "--dataset gsm8k"
  j g_${t}_edit $t "--dataset gsm8k --lora $E/${t}_proj_L14-26_a0.5"
  j g_${t}_loop $t "--dataset gsm8k --loop-stop"
done
} > scripts/overnight/jobs_stageC.tsv
