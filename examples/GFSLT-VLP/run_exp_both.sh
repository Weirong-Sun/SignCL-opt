#!/bin/bash
# 实验一和实验二合在一起。等前两个实验结束后再跑，使用空出来的 GPU 0,1,2,3。
# 在 examples/GFSLT-VLP 目录下运行：bash run_exp_both.sh
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0,1,2,3
/opt/conda/envs/SignCL-opt-38/bin/python -m torch.distributed.launch \
  --nproc_per_node=4 --master_port=1152 --use_env \
  train_dsl_SignCL.py \
  --batch-size 2 --epochs 200 --opt sgd --lr 0.01 \
  --output_dir out/dsl_LLMD_bs8_topic_sent \
  --config ./configs/config_gloss_free.yaml \
  --finetune out/new_VLP_SignCL/best_checkpoint.pth \
  --decoder-type LLMD \
  --stream-topic --stream-sent --stream-sent-weight 0.01
