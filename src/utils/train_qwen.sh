#!/bin/bash
cd /mnt/workspace/stock_news_analyzer/LLaMA-Factory
export HF_ENDPOINT=https://hf-mirror.com
export PYTHONPATH=src:$PYTHONPATH
python src/train.py \
    --model_name_or_path Qwen/Qwen1.5-1.8B-Chat \
    --template qwen \
    --dataset stock_news \
    --dataset_dir ../data/train \
    --stage sft \
    --do_train true \
    --finetuning_type lora \
    --output_dir ../output/stock_news_sft \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-4 \
    --num_train_epochs 3 \
    --max_length 1024 \
    --logging_steps 10 \
    --save_steps 200 \
    --fp16 true
