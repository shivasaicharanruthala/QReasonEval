#!/bin/bash
# Phase A (Dec 16): the checks that decide whether the claim survives.
#  - "it just stops thinking": NoThinking prompt, budget forcing at ~3k tokens, stronger penalties (MATH-500)
#  - controls: random direction, shuffled-label direction (dev set, same layers/alpha as the chosen edit)
#  - ablations: o_proj only, down_proj only, direction taken from BF16 traces (dev set)
#  - side effects: WikiText-2 perplexity with the edit merged
# Dev = MATH train 100-199 (held out). One GPU job at a time.
R=/workspace/wsp-audit; C=/workspace/ckpt; E=/workspace/edits; A3=$C/r1d-1.5b-awq-w3g128
PY='$( [ -x /root/venv/bin/python ] && echo /root/venv/bin/python || echo /workspace/venvs/main/bin/python )'
EV="$PY $R/scripts/run_eval.py --model r1-distill-qwen-1.5b --dtype bfloat16 --gpu-mem 0.88"
DEV="--model-path $A3 --dataset math_train --offset 100 --n 100 --tag awq3-dev"
TEST="--model-path $A3 --dataset math500 --tag awq3"
BE="$PY $R/scripts/build_edit.py"
AD="--layers 14-26 --alpha 0.5"
{
echo -e "wait_s3\t-\tmain\tuntil grep -q 'worker finished' /workspace/queue_stage3/status.log; do sleep 60; done"
echo -e "t_nothink\t-\tmain\t$EV $TEST --no-thinking"
echo -e "t_bf3000\t-\tmain\t$EV $TEST --think-budget 3000"
echo -e "dirs_rand\t-\tmain\t$BE random --model-path $A3 --seed 0 --out $E/dirs_random_s0.pt"
echo -e "ad_rand\tdirs_rand\tmain\t$BE adapter --base $A3 --dirs $E/dirs_random_s0.pt $AD --out $E/awq3_rand_L14-26_a0.5"
echo -e "dev_rand\tad_rand\tmain\t$EV $DEV --lora $E/awq3_rand_L14-26_a0.5"
echo -e "dirs_shuf\t-\tmain\t$BE directions --model-path $A3 --traces $R/results/math_train_r1-distill-qwen-1.5b_awq3-sweep_noedit_plain_s0.jsonl --shuffle-labels --out $E/dirs_awq3_shuffled.pt"
echo -e "ad_shuf\tdirs_shuf\tmain\t$BE adapter --base $A3 --dirs $E/dirs_awq3_shuffled.pt $AD --out $E/awq3_shuf_L14-26_a0.5"
echo -e "dev_shuf\tad_shuf\tmain\t$EV $DEV --lora $E/awq3_shuf_L14-26_a0.5"
echo -e "ad_attn\t-\tmain\t$BE adapter --base $A3 --dirs $E/dirs_awq3_marker.pt $AD --targets o_proj --out $E/awq3_proj_L14-26_a0.5_attn"
echo -e "dev_attn\tad_attn\tmain\t$EV $DEV --lora $E/awq3_proj_L14-26_a0.5_attn"
echo -e "ad_mlp\t-\tmain\t$BE adapter --base $A3 --dirs $E/dirs_awq3_marker.pt $AD --targets down_proj --out $E/awq3_proj_L14-26_a0.5_mlp"
echo -e "dev_mlp\tad_mlp\tmain\t$EV $DEV --lora $E/awq3_proj_L14-26_a0.5_mlp"
echo -e "tr_bf16\t-\tmain\t$EV --dataset math_train --n 100 --tag bf16-sweep"
echo -e "dirs_bf16\ttr_bf16\tmain\t$BE directions --model-path deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --traces $R/results/math_train_r1-distill-qwen-1.5b_bf16-sweep_noedit_plain_s0.jsonl --out $E/dirs_bf16_marker.pt"
echo -e "ad_bf16dir\tdirs_bf16\tmain\t$BE adapter --base $A3 --dirs $E/dirs_bf16_marker.pt $AD --out $E/awq3_bf16dir_L14-26_a0.5"
echo -e "dev_bf16dir\tad_bf16dir\tmain\t$EV $DEV --lora $E/awq3_bf16dir_L14-26_a0.5"
echo -e "ppl_edit\t-\tmain\t$PY $R/scripts/ppl.py --out $R/results/ppl_wikitext2_edit.json --edit $E/dirs_awq3_marker.pt 14-26 0.5 --name bf16 deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --name awq4 $C/r1d-1.5b-awq-w4g128 --name awq3 $A3 --name gptq4 $C/r1d-1.5b-gptq-w4g128 --name gptq3 $C/r1d-1.5b-gptq-w3g128"
echo -e "t_mp6\t-\tmain\t$EV $TEST --marker-penalty 6"
echo -e "t_mp10\t-\tmain\t$EV $TEST --marker-penalty 10"
} > jobs_phaseA.tsv
