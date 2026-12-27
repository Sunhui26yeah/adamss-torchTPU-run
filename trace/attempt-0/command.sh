#!/bin/bash
# Attempt 0 (smoke): ORIGINAL code, unmodified, smoke caps. Host issta-v5e1 (TPU v5e-1), code at 190b214897c0d72d04b1ce05bb70939d01b2ee19
cd ~/adamss && git checkout -q 190b214897c0d72d04b1ce05bb70939d01b2ee19
export CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
~/venv_adamss_tpu/bin/python harness/steplog.py NLU_GLUE_adamss.py --model_name_or_path FacebookAI/roberta-large --task rte --max_length 512 --head_lr 0.005 --fft_lr 0.005 --weight_decay 0.5 --bs 32 --scale 49.0 --seed 0 --adamss_R 100 --adamss_K 10 --tt 3 --adamss_ri 1 --target_KK 40 --MODE_SA True --num_epoch 2 --init_warmup 0 --final_warmup 1 --mask_interval 1
