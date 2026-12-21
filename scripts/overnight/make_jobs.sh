#!/bin/bash
# Writes jobs.tsv for the 2026-12-15 overnight grid: GPTQ checkpoints, perplexity, penalty sweep,
# full MATH-500 runs. Columns: id <TAB> deps (comma list or -) <TAB> env (main|qrm) <TAB> command.
# Jobs are listed in the order the two workers should pick them up.
R=/workspace/wsp-audit; Q=/workspace/qrm; C=/workspace/ckpt
EV="python $R/scripts/run_eval.py --model r1-distill-qwen-1.5b --dtype bfloat16 --gpu-mem 0.44"
LAM='$(python -c "import json;print(json.load(open(\"'$R'/results/lambda_choice.json\"))[\"BITS\"][\"lambda\"])")'
LAMBDAS="0.5 1 2 3 4"
GPTQ="cd $Q && python -m methods.quarot_gptq.save_fake_quant --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --w_clip --w_asym --w_groupsize 128 --act_order --tp 1 --cal_dataset reasoning-numina-math-1.5"
sweep() {  # $1 = bits
  echo -e "sw_awq$1_0\t-\tmain\t$EV --model-path $C/r1d-1.5b-awq-w$1g128 --dataset math_train --n 100 --tag awq$1-sweep"
  for L in $LAMBDAS; do
    echo -e "sw_awq$1_$L\t-\tmain\t$EV --model-path $C/r1d-1.5b-awq-w$1g128 --dataset math_train --n 100 --tag awq$1-sweep --marker-penalty $L"
  done
}
full0() { echo -e "f_$1$2_0\t$3\tmain\t$EV --model-path $C/r1d-1.5b-$1-w$2g128 --dataset math500 --tag $1$2"; }
fullL() { echo -e "f_$1$2_lam\t$3\tmain\t$EV --model-path $C/r1d-1.5b-$1-w$2g128 --dataset math500 --tag $1$2 --marker-penalty ${LAM/BITS/awq$2}"; }
SW3=$(for L in 0 $LAMBDAS; do printf "sw_awq3_%s," $L; done)
SW4=$(for L in 0 $LAMBDAS; do printf "sw_awq4_%s," $L; done)
{
echo -e "calib\t-\tmain\tpython $R/scripts/gen_calib.py --n 256 --gpu-mem 0.44 --out $Q/datasets/gen_data/DeepSeek-R1-Distill-Qwen-1.5B/NuminaMath-1.5.jsonl"
sweep 3
echo -e "gptq3\tcalib\tqrm\t$GPTQ --w_bits 3 --save_qmodel_path $C/r1d-1.5b-gptq-w3g128"
echo -e "gptq4\tcalib\tqrm\t$GPTQ --w_bits 4 --save_qmodel_path $C/r1d-1.5b-gptq-w4g128"
sweep 4
echo -e "ppl\tgptq3,gptq4\tmain\tpython $R/scripts/ppl.py --out $R/results/ppl_wikitext2.json --name bf16 deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --name awq4 $C/r1d-1.5b-awq-w4g128 --name awq3 $C/r1d-1.5b-awq-w3g128 --name awq2 $C/r1d-1.5b-awq-w2g128 --name gptq4 $C/r1d-1.5b-gptq-w4g128 --name gptq3 $C/r1d-1.5b-gptq-w3g128"
full0 awq 3 -
full0 gptq 3 gptq3
echo -e "select\t${SW3}${SW4%,}\tmain\tpython $R/scripts/select_lambda.py --tags awq4 awq3"
fullL awq 3 select
fullL gptq 3 gptq3,select
full0 awq 4 -
full0 gptq 4 gptq4
fullL awq 4 select
fullL gptq 4 gptq4,select
} > jobs.tsv
