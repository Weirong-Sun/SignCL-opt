#!/bin/bash
# 实验二：画面序列平均成一个点，靠近译文词槽近邻，远离其他句子。使用 GPU 4,5,6,7。
# 在 examples/GFSLT-VLP 目录下运行：bash run_exp_sent.sh
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=4,5,6,7
/opt/conda/envs/SignCL-opt-38/bin/python -m torch.distributed.launch \
  --nproc_per_node=4 --master_port=1151 --use_env \
  train_dsl_SignCL.py \
  --batch-size 2 --epochs 200 --opt sgd --lr 0.01 \
  --output_dir out/dsl_LLMD_bs8_sent \
  --config ./configs/config_gloss_free.yaml \
  --finetune out/new_VLP_SignCL/best_checkpoint.pth \
  --decoder-type LLMD \
  --stream-sent --stream-sent-weight 0.01
