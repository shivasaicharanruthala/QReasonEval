#!/bin/bash
# Stage G1c (Dec 19, 3 AM): Qwen3 redo. (1) The first Qwen3 run got empty prompts (Qwen3's template renders list
# content as an empty message; build_prompt now falls back to string content). Its files are moved aside, not used.
# (2) qrm's venv has transformers 4.47 (no Qwen3): install 4.51.3 into the pod-local copy /root/venvq only.
# Runs after the G1b worker (pid G1B_PID) exits.
R=/workspace/wsp-audit; L=/root/ckpt; Q3=Qwen/Qwen3-1.7B
PY=/root/venv/bin/python
EVQ="$PY $R/scripts/run_eval.py --dtype bfloat16 --gpu-mem 0.88 --model qwen3-1.7b --dataset math500"
{
echo -e "c_wait\t-\tmain\twhile kill -0 ${G1B_PID:-0} 2>/dev/null; do sleep 30; done; mkdir -p $R/results/_bad_qwen3_emptyprompt && mv $R/results/math500_qwen3-1.7b_bf16_noedit_plain_s0.* $R/results/_bad_qwen3_emptyprompt/ ; true"
echo -e "c_tf\tc_wait\tmain\tpip install -q uv && uv pip install --python /root/venvq/bin/python transformers==4.51.3 && /root/venvq/bin/python -c 'import transformers.models.qwen3'"
echo -e "c_awqq3\tc_tf\tqrm\tmkdir -p $L && python $R/scripts/overnight/patch_qrm_qwen3.py /workspace/qrm /root/qrm3 && cd /root/qrm3 && python -m methods.awq.run_awq --model $Q3 --w_bits 3 --w_groupsize 128 --w_asym --save_qmodel_path $L/qwen3-1.7b-awq-w3g128"
echo -e "c_q3_bf16_none\tc_wait\tmain\t$EVQ --model-path $Q3 --tag bf16"
echo -e "c_q3_awq3_none\tc_awqq3\tmain\t$EVQ --model-path $L/qwen3-1.7b-awq-w3g128 --tag awq3"
echo -e "c_q3_awq3_b8k\tc_awqq3\tmain\t$EVQ --model-path $L/qwen3-1.7b-awq-w3g128 --tag awq3 --think-budget 8192"
} > scripts/overnight/jobs_stageG1c.tsv
