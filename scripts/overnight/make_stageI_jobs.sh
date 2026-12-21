#!/bin/bash
# Stage I (Dec 20, 1:40 AM): final experimental round, two GPUs, shared state /workspace/queueI.
#  I0 (GPU 0): history repair robustness: 3 more continuation seeds on AWQ-3 histories at 8k; the same repairs on
#      BF16 histories (4 seeds, 4k and 8k); AWQ-3 continuing the repaired AWQ-3 histories (8k); last-layer tests.
#  I1 (GPU 1): calibration-dependent method rankings: draws 1-4 (seed 42 exists), methods none / 8k budget /
#      marker penalty / edit / edit + 8k, first 200 MATH-500; the edit uses the seed-42 direction (as in Stage F2);
#      remaining last-layer tests.
R=/workspace/wsp-audit; C=/workspace/ckpt; E=/workspace/edits; L=/root/ckpt; LE=/root/edits
BF=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B; AQ=$C/r1d-1.5b-awq-w3g128
PY=/root/venv/bin/python
HR="cd $R && $PY scripts/history_repair.py"
EV="$PY $R/scripts/run_eval.py --dtype bfloat16 --gpu-mem 0.88 --model r1-distill-qwen-1.5b --dataset math500 --n 200"
rs(){ # id layers
  echo -e "ll_build_$1\t-\tmain\tmkdir -p $L && $PY $R/scripts/restore_layers.py --qckpt $AQ --bf16 $BF --layers $2 --modules all --out $L/awq3-restoreAll-$1"
  echo -e "ll_eval_$1\tll_build_$1\tmain\t$EV --model-path $L/awq3-restoreAll-$1 --tag awq3-restoreAll$1 && rm -rf $L/awq3-restoreAll-$1"
}
{
for s in 2 3 4; do echo -e "hr_t8k_s$s\t-\tmain\t$HR --points 8192 --seed $s --tag bf16_cont_t8k_s$s"; done
for s in 1 2 3 4; do echo -e "hrbf_s$s\t-\tmain\t$HR --prefix-source bf16 --points 4096,8192 --seed $s --tag bf16hist_bf16cont_s$s"; done
echo -e "hrq_t8k\t-\tmain\t$HR --cont-path $AQ --points 8192 --seed 1 --tag awq3_cont_t8k_s1"
rs L27 27
rs L26 26
rs W27a 0,1,5,6,8,13,14,15,18,19,24,26,27
} > scripts/overnight/jobs_stageI0.tsv
{
for cs in 1 2 3 4; do
  echo -e "cs${cs}_q\t-\tqrm\tmkdir -p $L && cd /workspace/qrm && CALIB_SEED=$cs python -m methods.awq.run_awq --model $BF --w_bits 3 --w_groupsize 128 --w_asym --save_qmodel_path $L/r1d-1.5b-awq-w3g128-cs$cs"
  echo -e "cs${cs}_ad\tcs${cs}_q\tmain\tmkdir -p $LE && $PY $R/scripts/build_edit.py adapter --base $L/r1d-1.5b-awq-w3g128-cs$cs --dirs $E/dirs_awq3_marker.pt --layers 14-26 --alpha 0.5 --out $LE/awq3cs${cs}_proj_L14-26_a0.5"
  CK=$L/r1d-1.5b-awq-w3g128-cs$cs; T="--model-path $CK --tag awq3cs${cs}r"
  if [ $cs -ge 3 ]; then
    echo -e "cs${cs}_none\tcs${cs}_q\tmain\t$EV $T"
    echo -e "cs${cs}_b8k\tcs${cs}_q\tmain\t$EV $T --think-budget 8192"
  fi
  echo -e "cs${cs}_mp3\tcs${cs}_q\tmain\t$EV $T --marker-penalty 3"
  echo -e "cs${cs}_edit\tcs${cs}_ad\tmain\t$EV $T --lora $LE/awq3cs${cs}_proj_L14-26_a0.5"
  echo -e "cs${cs}_editb8k\tcs${cs}_ad\tmain\t$EV $T --lora $LE/awq3cs${cs}_proj_L14-26_a0.5 --think-budget 8192"
done
rs L26-27 26,27
rs W27b 3,5,6,14,15,16,17,18,19,22,24,25,27
rs X27a 2,4,5,6,7,8,9,20,21,22,23,24,25
rs X27b 2,3,7,8,9,14,16,18,19,20,22,23,24
} > scripts/overnight/jobs_stageI1.tsv
