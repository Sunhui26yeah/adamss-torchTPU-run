#!/bin/bash
# Attempt 2 (smoke): + micro-batch gradient accumulation on the TPU. Host issta-v5e1, code at a1054da13bd26efa1d8279a8ccf1aa4634b61fe9
cd ~/adamss && git checkout -q a1054da13bd26efa1d8279a8ccf1aa4634b61fe9
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
~/venv_adamss_tpu/bin/python harness/steplog.py NLU_GLUE_adamss.py --model_name_or_path FacebookAI/roberta-large --task rte --max_length 512 --head_lr 0.005 --fft_lr 0.005 --weight_decay 0.5 --bs 32 --scale 49.0 --seed 0 --adamss_R 100 --adamss_K 10 --tt 3 --adamss_ri 1 --target_KK 40 --MODE_SA True --num_epoch 2 --init_warmup 0 --final_warmup 1 --mask_interval 1
