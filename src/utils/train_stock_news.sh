#!/bin/bash

cd /mnt/workspace/stock_news_analyzer/LLaMA-Factory

export PYTHONPATH=/mnt/workspace/stock_news_analyzer/LLaMA-Factory/src:$PYTHONPATH

python src/llamafactory/train/sft.py \
    --model_name_or_path Qwen/Qwen1.5-7B-Chat \
    --template qwen \
    --dataset stock_news \
    --dataset_dir /mnt/workspace/stock_news_analyzer/data/train \
    --training_data train_sft.jsonl \
    --stage sft \
    --do_train true \
    --finetuning_type lora \
    --lora_target all \
    --lora_rank 8 \
    --lora_alpha 32 \
    --lora_dropout 0.1 \
    --output_dir /mnt/workspace/stock_news_analyzer/output/stock_news_sft \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --learning_rate 1e-4 \
    --num_train_epochs 3 \
    --max_length 2048 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --logging_steps 10 \
    --save_steps 200 \
    --fp16 true \
    --optim adamw_torch \
    --overwrite_cache true \
    --report_to none
