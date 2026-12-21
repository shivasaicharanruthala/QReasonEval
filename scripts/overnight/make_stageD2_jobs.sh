#!/bin/bash
# Stage D2 (Dec 17): stop-signal rerun that also measures the probability of overthinking markers after the
# first correct answer (does quantization raise the urge to re-verify, rather than lower the urge to stop?)
R=/workspace/wsp-audit; C=/workspace/ckpt; E=/workspace/edits; RES=$R/results
PY='$( [ -x /root/venv/bin/python ] && echo /root/venv/bin/python || echo /workspace/venvs/main/bin/python )'
BF=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
SS="$PY $R/scripts/stop_signal.py --dirs $E/dirs_awq3_marker.pt --n 120 --max-tokens 12000 \
 --model bf16=$BF --model bf16+edit=$BF --model awq3=$C/r1d-1.5b-awq-w3g128 --model awq3+edit=$C/r1d-1.5b-awq-w3g128 --model gptq3=$C/r1d-1.5b-gptq-w3g128"
{
echo -e "ss2_awq3traces\t-\tmain\t$SS --traces $RES/math500_r1-distill-qwen-1.5b_awq3_noedit_plain_s0.jsonl --out $RES/stop_signal2_awq3traces.json"
echo -e "ss2_bf16traces\t-\tmain\t$SS --traces $RES/math500_r1-distill-qwen-1.5b_bf16_noedit_plain_s0.jsonl --out $RES/stop_signal2_bf16traces.json"
# Dec 17: the remaining loop-edit runs follow the mechanism rerun (they are slow: chunked generation);
# the BF16 MATH-500 loop-stop rerun is dropped (loop-stop failed in every setting already run)
grep -P "^le_(m_gptq3|m_bf16|a_awq3|a_bf16)\t" scripts/overnight/jobs_stageD.tsv
grep -P "^g_" scripts/overnight/jobs_stageD.tsv   # GSM8K jobs, moved behind the mechanism rerun
} > scripts/overnight/jobs_stageD2.tsv
