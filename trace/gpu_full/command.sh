#!/bin/bash
# GPU full reference run (ORIGINAL code at main = commit 1 code + measurement harness), host issta-g2 (1x L4)
cd ~/adamss
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
~/venv_adamss/bin/python harness/steplog.py NLU_GLUE_adamss.py --model_name_or_path FacebookAI/roberta-large --task rte --max_length 512 --head_lr 0.005 --fft_lr 0.005 --weight_decay 0.5 --bs 32 --scale 49.0 --seed 0 --adamss_R 100 --adamss_K 10 --tt 3 --adamss_ri 1 --target_KK 40 --MODE_SA True --num_epoch 100 --init_warmup 5 --final_warmup 95 --mask_interval 10
