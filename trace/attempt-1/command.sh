#!/bin/bash
# Attempt 1 (smoke): TPU device selection + CPU kthvalue + highest fp32 matmul precision. Host issta-v5e1, code at 3e8187a8f4552e0b054cbd206dfb013478f51096
cd ~/adamss && git checkout -q 3e8187a8f4552e0b054cbd206dfb013478f51096
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
~/venv_adamss_tpu/bin/python harness/steplog.py NLU_GLUE_adamss.py --model_name_or_path FacebookAI/roberta-large --task rte --max_length 512 --head_lr 0.005 --fft_lr 0.005 --weight_decay 0.5 --bs 32 --scale 49.0 --seed 0 --adamss_R 100 --adamss_K 10 --tt 3 --adamss_ri 1 --target_KK 40 --MODE_SA True --num_epoch 2 --init_warmup 0 --final_warmup 1 --mask_interval 1
