#!/bin/bash
# Stage E (Dec 17): 7B check. Does 3-bit AWQ make R1-Distill-Qwen-7B overthink the way it does the 1.5B?
# Same quantizer settings as the 1.5B (AWQ, 3 bits, group 128, asymmetric). First 100 MATH-500 problems,
# 32k thinking budget as everywhere else. Run alone on the GPU (7B leaves little room for the KV cache).
R=/workspace/wsp-audit; C=/workspace/ckpt; BF=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
PY='$( [ -x /root/venv/bin/python ] && echo /root/venv/bin/python || echo /workspace/venvs/main/bin/python )'
EV="$PY $R/scripts/run_eval.py --model r1-distill-qwen-7b --dtype bfloat16 --gpu-mem 0.92 --dataset math500 --n 100"
{
echo -e "awq7b3\t-\tqrm\tcd /workspace/qrm && python -m methods.awq.run_awq --model $BF --w_bits 3 --w_groupsize 128 --w_asym --save_qmodel_path $C/r1d-7b-awq-w3g128"
echo -e "e7_bf16_none\t-\tmain\t$EV --model-path $BF --tag bf16"
echo -e "e7_awq3_none\tawq7b3\tmain\t$EV --model-path $C/r1d-7b-awq-w3g128 --tag awq3"
echo -e "e7_awq3_b8k\tawq7b3\tmain\t$EV --model-path $C/r1d-7b-awq-w3g128 --tag awq3 --think-budget 8192"
echo -e "e7_bf16_b8k\t-\tmain\t$EV --model-path $BF --tag bf16 --think-budget 8192"
} > scripts/overnight/jobs_stageE.tsv

# Stage E2 (Dec 18): the first AWQ run hit the network volume's 100 GB quota while saving. The 7B
# checkpoint goes to the pod's local disk instead (lost if the pod restarts; fine for this check).
L=/root/ckpt
{
echo -e "awq7b3_local\t-\tqrm\tmkdir -p $L && cd /workspace/qrm && python -m methods.awq.run_awq --model $BF --w_bits 3 --w_groupsize 128 --w_asym --save_qmodel_path $L/r1d-7b-awq-w3g128"
echo -e "e7_awq3_none\tawq7b3_local\tmain\t$EV --model-path $L/r1d-7b-awq-w3g128 --tag awq3"
echo -e "e7_awq3_b8k\tawq7b3_local\tmain\t$EV --model-path $L/r1d-7b-awq-w3g128 --tag awq3 --think-budget 8192"
} > scripts/overnight/jobs_stageE2.tsv

# Stage E3 (Dec 18): 3-bit AWQ barely hurts the 7B (90% vs 92% BF16, 4% capped). Does more damage (2-bit)
# bring back the 1.5B pattern? Same settings, 2 bits; checkpoint on local disk (the 3-bit one is removed first).
{
echo -e "awq7b2_local\t-\tqrm\trm -rf $L/r1d-7b-awq-w3g128 && mkdir -p $L && cd /workspace/qrm && python -m methods.awq.run_awq --model $BF --w_bits 2 --w_groupsize 128 --w_asym --save_qmodel_path $L/r1d-7b-awq-w2g128"
echo -e "e7_awq2_none\tawq7b2_local\tmain\t$EV --model-path $L/r1d-7b-awq-w2g128 --tag awq2"
echo -e "e7_awq2_b8k\tawq7b2_local\tmain\t$EV --model-path $L/r1d-7b-awq-w2g128 --tag awq2 --think-budget 8192"
} > scripts/overnight/jobs_stageE3.tsv
