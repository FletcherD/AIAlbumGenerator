#!/bin/bash
# Train the album cover LoRA on Stable Diffusion 1.5. Resumes from the latest checkpoint.
# Needs a clone of https://github.com/huggingface/diffusers in ./diffusers
set -e
cd "$(dirname "$0")/.."
config() { uv run python -c "from albumgen import config; print(config.$1)"; }

uv run accelerate launch diffusers/examples/text_to_image/train_text_to_image_lora.py \
  --pretrained_model_name_or_path="$(config STABLE_DIFFUSION_BASE)" \
  --dataset_name="$(config IMAGE_DIR)" \
  --dataloader_num_workers=8 \
  --resolution=512 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --max_train_steps=30000 \
  --learning_rate=1e-04 \
  --max_grad_norm=1 \
  --lr_scheduler="cosine" \
  --lr_warmup_steps=0 \
  --output_dir="$(config ARTWORK_LORA_DIR)" \
  --checkpointing_steps=100 \
  --checkpoints_total_limit=5 \
  --validation_prompt="Disco, Funk, Synth-pop, Electro album by Daft Punk titled 'Random Access Memories' from 2013, tracks include Get Lucky, Doin' It Right, Lose Yourself To Dance" \
  --seed=42 \
  --report_to=wandb \
  --resume_from_checkpoint="latest"
