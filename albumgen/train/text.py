"""Fine-tune a language model on the album description or review dataset.

GPT-2 models are fine-tuned in full. Mistral and Qwen models get a LoRA adapter, on a
4-bit quantized base for the 4B and 7B models.
"""
import argparse
import json

import torch
import wandb
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from albumgen import config
from albumgen.text_model import ALBUM_TOKEN, REVIEW_TOKEN, quantization_config

GPT2_MODELS = {
    'gpt2': 'gpt2',
    'gpt2-medium': 'gpt2-medium',
    'gpt2-large': 'gpt2-large',
    'gpt2-xl': 'gpt2-xl',
}
LORA_MODELS = {
    'mistral-7b': 'mistralai/Mistral-7B-v0.1',
    'mistral-7b-instruct': 'mistralai/Mistral-7B-Instruct-v0.1',
    'qwen2.5-1.5b': 'Qwen/Qwen2.5-1.5B',
    'qwen2.5-3b': 'Qwen/Qwen2.5-3B',
    'qwen2.5-7b': 'Qwen/Qwen2.5-7B',
    'qwen2.5-1.5b-instruct': 'Qwen/Qwen2.5-1.5B-Instruct',
    'qwen2.5-3b-instruct': 'Qwen/Qwen2.5-3B-Instruct',
    'qwen2.5-7b-instruct': 'Qwen/Qwen2.5-7B-Instruct',
    'qwen3-4b': 'Qwen/Qwen3-4B',
    'qwen3-1.7b': 'Qwen/Qwen3-1.7B',
}
MODELS = {**GPT2_MODELS, **LORA_MODELS}

LORA_TARGET_MODULES = ['q_proj', 'v_proj', 'k_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']

DEFAULT_DATASETS = {'descriptions': config.DESCRIPTION_DATASET, 'reviews': config.REVIEW_DATASET}

SAMPLE_PROMPTS = {
    'descriptions': 'Artist:',
    'reviews': f'{ALBUM_TOKEN}Artist: Radiohead\nTitle: OK Computer\nGenre: Alternative Rock\nYear: 1997{REVIEW_TOKEN}',
}


def uses_lora(model_key):
    return model_key in LORA_MODELS


def is_quantized(model_key):
    return '7b' in model_key or '4b' in model_key


class SampleGenerationCallback(TrainerCallback):
    """Print (and log to wandb) a generated sample each time a checkpoint is saved."""

    def __init__(self, tokenizer, task, max_new_tokens=256):
        self.tokenizer = tokenizer
        self.prompt = SAMPLE_PROMPTS[task]
        self.max_new_tokens = max_new_tokens

    def on_save(self, args, state, control, model=None, **kwargs):
        model.eval()
        input_ids = self.tokenizer.encode(self.prompt, return_tensors='pt').to(next(model.parameters()).device)
        with torch.no_grad():
            output = model.generate(
                input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=self.max_new_tokens,
                temperature=0.8,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
        model.train()

        generated = self.tokenizer.decode(output[0], skip_special_tokens=False).split(self.tokenizer.eos_token)[0]
        print(f"\n{'=' * 60}\nGENERATED SAMPLE AT STEP {state.global_step}\n{'=' * 60}\n{generated}\n{'=' * 60}\n")
        if wandb.run is not None:
            wandb.log({'step': state.global_step, 'sample_prompt': self.prompt, 'sample_generated': generated})


class CausalLMCollator(DataCollatorForLanguageModeling):
    """Pads a batch and trains on every real token.

    The stock collator ignores each token equal to the pad token. The pad token here is the
    end-of-text token, so with it the model never learns to end a text.
    """

    def torch_call(self, examples):
        batch = super().torch_call(examples)
        batch['labels'] = batch['input_ids'].masked_fill(batch['attention_mask'] == 0, -100)
        return batch


def load_texts(dataset_path, task, eos_token):
    """Training texts from a JSONL dataset in the format of the given task."""
    texts = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            if task == 'descriptions':
                if item['text'].strip():
                    texts.append(item['text'])
            else:
                texts.append(f"{ALBUM_TOKEN}{item['input']}{REVIEW_TOKEN}{item['output']}{eos_token}")
    return texts


def setup_model_and_tokenizer(model_key, task):
    model_name = MODELS[model_key]
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if not uses_lora(model_key):
        model = AutoModelForCausalLM.from_pretrained(model_name)
        if task == 'reviews':
            tokenizer.add_special_tokens({'additional_special_tokens': [ALBUM_TOKEN, REVIEW_TOKEN]})
            model.resize_token_embeddings(len(tokenizer))
        tokenizer.pad_token = tokenizer.eos_token
        return model, tokenizer

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantized = is_quantized(model_key)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config() if quantized else None,
        device_map='auto',
        trust_remote_code=True,
        dtype=None if quantized else torch.float16,
    )
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        target_modules=LORA_TARGET_MODULES,
    ))
    model.print_trainable_parameters()
    model.enable_input_require_grads()
    return model, tokenizer


def tokenize(examples, tokenizer, max_length, model_key):
    if not uses_lora(model_key):
        return tokenizer(examples['text'], truncation=True, padding=False, max_length=max_length)
    return tokenizer(examples['text'], truncation=True, padding=True, max_length=max_length)


def lora_batch_size(model_key, task):
    """(per-device batch size, gradient accumulation steps) that fit a 12 GB GPU."""
    descriptions = task == 'descriptions'
    if '1.5b' in model_key or '1.7b' in model_key:
        return 2, 4 if descriptions else 8
    if '4b' in model_key:
        return 1, 8 if descriptions else 16
    return (2 if descriptions else 1), (8 if descriptions else 16)


def training_arguments(model_key, task, output_dir, args):
    common = dict(
        output_dir=output_dir,
        num_train_epochs=args.epochs,
        warmup_steps=100,
        save_steps=args.save_steps,
        save_strategy='steps',
        report_to='wandb' if args.wandb else 'none',
    )
    if not uses_lora(model_key):
        return TrainingArguments(
            **common,
            per_device_train_batch_size=8,
            gradient_accumulation_steps=2,
            logging_steps=100,
            save_total_limit=5,
            dataloader_drop_last=True,
            fp16=torch.cuda.is_available(),
        )
    batch_size, gradient_accumulation_steps = lora_batch_size(model_key, task)
    return TrainingArguments(
        **common,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        weight_decay=0.01,
        logging_steps=50,
        dataloader_pin_memory=False,
        gradient_checkpointing=False,
        fp16=True,
        remove_unused_columns=False,
    )


def latest_checkpoint(output_dir):
    checkpoints = list(output_dir.glob('checkpoint-*'))
    if not checkpoints:
        return None
    return max(checkpoints, key=lambda path: int(path.name.split('-')[1]))


def main():
    parser = argparse.ArgumentParser(description='Fine-tune a language model on an album dataset',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--model', required=True, choices=list(MODELS), help='Base model to fine-tune')
    parser.add_argument('--task', required=True, choices=['descriptions', 'reviews'],
                        help='descriptions (unconditional) or reviews (conditioned on an album description)')
    parser.add_argument('--dataset', help='Dataset JSONL file (default: the dataset of the task)')
    parser.add_argument('--epochs', type=int, default=3, help='Number of training epochs')
    parser.add_argument('--max-length', type=int, default=512, help='Maximum sequence length in tokens')
    parser.add_argument('--save-steps', type=int, default=500, help='Steps between checkpoint saves')
    parser.add_argument('--output-dir', help='Output directory (default: <model>_<task>_finetuned in the repo)')
    parser.add_argument('--wandb', action='store_true', help='Log to wandb')
    parser.add_argument('--no-samples', action='store_true', help='Do not generate a sample at each checkpoint')
    args = parser.parse_args()

    dataset_path = args.dataset or DEFAULT_DATASETS[args.task]
    output_dir = config.ROOT / f"{args.model.replace('-', '_')}_{args.task}_finetuned"
    if args.output_dir:
        output_dir = config.ROOT / args.output_dir
    print(f'Model: {args.model}\nTask: {args.task}\nDataset: {dataset_path}\nOutput: {output_dir}\nEpochs: {args.epochs}')

    model, tokenizer = setup_model_and_tokenizer(args.model, args.task)

    dataset = Dataset.from_list([{'text': text} for text in load_texts(dataset_path, args.task, tokenizer.eos_token)])
    print(f'Loaded {len(dataset)} training examples')
    if args.task == 'reviews':
        dataset = dataset.shuffle(seed=69)
    tokenized_dataset = dataset.map(
        lambda examples: tokenize(examples, tokenizer, args.max_length, args.model),
        batched=True,
        remove_columns=dataset.column_names,
    )

    trainer = Trainer(
        model=model,
        args=training_arguments(args.model, args.task, str(output_dir), args),
        data_collator=CausalLMCollator(
            tokenizer=tokenizer, mlm=False, pad_to_multiple_of=8 if uses_lora(args.model) else None),
        train_dataset=tokenized_dataset,
        callbacks=[] if args.no_samples else [SampleGenerationCallback(tokenizer, args.task)],
    )

    checkpoint = latest_checkpoint(output_dir)
    if checkpoint:
        print(f'Resuming from checkpoint: {checkpoint}')
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)

    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    print(f'Training completed! Model saved to {output_dir}')


if __name__ == '__main__':
    main()
