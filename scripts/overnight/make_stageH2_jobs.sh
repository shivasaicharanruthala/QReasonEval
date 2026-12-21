#!/bin/bash
# Stage H2/H3 (Dec 19, 12:30 PM): reviewer P0 + selected P1 checks and the counterfactual history-repair experiment.
# Run after the Stage H workers on each GPU exit (H0_PID, H1_PID). Shared state folder /workspace/queueH.
#  H2 (GPU 0): whole-layer restoration on all 500 problems (14-26, 1-13); calibration draw 1 (AWQ-3, no fix and
#      8k budget, all 500); perplexity (WikiText-2 and BF16 reasoning traces) for every checkpoint.
#  H3 (GPU 1): history repair (BF16 continues edited AWQ-3 histories); random-layer restoration controls (two seeded
#      13-layer sets, first 200, same size as 14-26); calibration draw 2 (no fix and 8k budget, all 500).
R=/workspace/wsp-audit; C=/workspace/ckpt; L=/root/ckpt
BF=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
PY=/root/venv/bin/python
EV="$PY $R/scripts/run_eval.py --dtype bfloat16 --gpu-mem 0.88 --model r1-distill-qwen-1.5b --dataset math500"
RA="1,6,8,9,11,12,13,15,16,20,24,26,27"; RB="2,3,4,6,8,12,14,15,18,20,21,24,25"   # random.Random(0/1).sample(range(28), 13)
quant(){ echo -e "cs$1_quant\t-\tqrm\tmkdir -p $L && cd /workspace/qrm && CALIB_SEED=$1 python -m methods.awq.run_awq --model $BF --w_bits 3 --w_groupsize 128 --w_asym --save_qmodel_path $L/r1d-1.5b-awq-w3g128-cs$1"; }
{
echo -e "h2_wait\t-\tmain\twhile kill -0 ${H0_PID:-0} 2>/dev/null; do sleep 30; done"
echo -e "rs500_14-26\th2_wait\tmain\t$EV --model-path $L/awq3-restoreAll-L14-26 --tag awq3-restoreAll500L14-26"
echo -e "rs500_1-13\th2_wait\tmain\t$EV --model-path $L/awq3-restoreAll-L1-13 --tag awq3-restoreAll500L1-13"
quant 1
echo -e "cs1_none\tcs1_quant\tmain\t$EV --model-path $L/r1d-1.5b-awq-w3g128-cs1 --tag awq3cs1full"
echo -e "cs1_b8k\tcs1_quant\tmain\t$EV --model-path $L/r1d-1.5b-awq-w3g128-cs1 --tag awq3cs1full --think-budget 8192"
NAMES="--name bf16 $BF --name awq3 $C/r1d-1.5b-awq-w3g128 --name awq3_cs1 $L/r1d-1.5b-awq-w3g128-cs1 --name awq3_cs2 $L/r1d-1.5b-awq-w3g128-cs2 --name gptq3 $C/r1d-1.5b-gptq-w3g128 --name restore_14-26 $L/awq3-restoreAll-L14-26 --name restore_1-13 $L/awq3-restoreAll-L1-13 --name restore_randA $L/awq3-restoreAll-randA --name restore_randB $L/awq3-restoreAll-randB"
echo -e "ppl_all\tcs2_quant\tmain\twhile [ ! -f /workspace/queueH/rsrandB_build.done ]; do sleep 30; done; $PY $R/scripts/ppl.py $NAMES --out $R/results/analysis/ppl_wikitext2_stageH.json && $PY $R/scripts/ppl.py $NAMES --text-jsonl $R/results/math500_r1-distill-qwen-1.5b_bf16_noedit_plain_s0.jsonl --out $R/results/analysis/ppl_reasoning_stageH.json"
} > scripts/overnight/jobs_stageH2.tsv
{
echo -e "h3_wait\t-\tmain\twhile kill -0 ${H1_PID:-0} 2>/dev/null; do sleep 30; done"
echo -e "hrepair\th3_wait\tmain\tcd $R && $PY scripts/history_repair.py --points 4096,8192"
echo -e "rsrandA_build\th3_wait\tmain\tmkdir -p $L && $PY $R/scripts/restore_layers.py --qckpt $C/r1d-1.5b-awq-w3g128 --bf16 $BF --layers $RA --modules all --out $L/awq3-restoreAll-randA"
echo -e "rsrandA_eval\trsrandA_build\tmain\t$EV --n 200 --model-path $L/awq3-restoreAll-randA --tag awq3-restoreAllrandA"
echo -e "rsrandB_build\th3_wait\tmain\tmkdir -p $L && $PY $R/scripts/restore_layers.py --qckpt $C/r1d-1.5b-awq-w3g128 --bf16 $BF --layers $RB --modules all --out $L/awq3-restoreAll-randB"
echo -e "rsrandB_eval\trsrandB_build\tmain\t$EV --n 200 --model-path $L/awq3-restoreAll-randB --tag awq3-restoreAllrandB"
quant 2
echo -e "cs2_none\tcs2_quant\tmain\t$EV --model-path $L/r1d-1.5b-awq-w3g128-cs2 --tag awq3cs2full"
echo -e "cs2_b8k\tcs2_quant\tmain\t$EV --model-path $L/r1d-1.5b-awq-w3g128-cs2 --tag awq3cs2full --think-budget 8192"
} > scripts/overnight/jobs_stageH3.tsv
