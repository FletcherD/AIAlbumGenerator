"""Fine-tune a language model on the album description or review dataset.

GPT-2 models are fine-tuned in full. Mistral and Qwen models get a LoRA adapter, on a
4-bit quantized base for the 4B and 7B models.
"""
import argparse
import json
import os
import random

import torch
import wandb
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from albumgen import config
from albumgen.release_format import cover_caption, review_prompt
from albumgen.text_model import quantization_config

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

DEFAULT_DATASETS = {'descriptions': config.DESCRIPTION_DATASET, 'reviews': config.REVIEW_TRAINING_DATASET}

SAMPLE_PROMPTS = {
    'descriptions': '',
    'reviews': review_prompt(cover_caption('The Jellied Devils', 'What Ever You Want', 'Rock, Garage Rock, Punk', 2012)),
}


def uses_lora(model_key):
    return model_key in LORA_MODELS


def is_quantized(model_key):
    return '7b' in model_key or '4b' in model_key


class SampleGenerationCallback(TrainerCallback):
    """Print (and log to wandb) a generated sample each time a checkpoint is saved."""

    def __init__(self, tokenizer, task, max_new_tokens=256):
        self.tokenizer = tokenizer
        self.prompt = (tokenizer.eos_token if task == 'descriptions' else '') + SAMPLE_PROMPTS[task]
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

        generated = self.tokenizer.decode(output[0], skip_special_tokens=True)
        print(f"\n{'=' * 60}\nGENERATED SAMPLE AT STEP {state.global_step}\n{'=' * 60}\n{generated}\n{'=' * 60}\n", flush=True)
        if wandb.run is not None:
            wandb.log({'step': state.global_step, 'sample_prompt': self.prompt, 'sample_generated': generated})


class CausalLMCollator:
    """Pads a batch and sets the labels: every real token after the example's prompt.

    Padding is told apart by position, not by token id, because the pad token is the end-of-text
    token and the model has to learn to produce that.
    """

    def __init__(self, tokenizer, pad_to_multiple_of=None):
        self.pad_token_id = tokenizer.pad_token_id
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features):
        length = max(len(feature['input_ids']) for feature in features)
        if self.pad_to_multiple_of:
            length = -(-length // self.pad_to_multiple_of) * self.pad_to_multiple_of
        input_ids = torch.full((len(features), length), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        labels = torch.full_like(input_ids, -100)
        for i, feature in enumerate(features):
            ids = torch.tensor(feature['input_ids'], dtype=torch.long)
            input_ids[i, :len(ids)] = ids
            attention_mask[i, :len(ids)] = 1
            labels[i, feature['prompt_length']:len(ids)] = ids[feature['prompt_length']:]
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels}


def load_examples(dataset_path, task, eos_token):
    """Training examples from a JSONL dataset: the full text, and the leading prompt that is not trained on."""
    examples = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            if task == 'descriptions':
                if item['text'].strip():
                    # generate_description starts a description after an EOS token, so training does too
                    examples.append({'prompt': '', 'text': eos_token + item['text'] + eos_token})
            else:
                prompt = review_prompt(item['caption'])
                examples.append({'prompt': prompt, 'text': f"{prompt} {item['review']}{eos_token}"})
    return examples


def split_validation(examples, task, count, seed=0):
    """Hold out about count examples for validation. Reviews are held out by album (all reviews
    sharing a prompt), so the validation loss measures reviews of albums not trained on."""
    rng = random.Random(seed)
    if task == 'descriptions':
        held_out = set(rng.sample(range(len(examples)), count))
    else:
        by_prompt = {}
        for i, example in enumerate(examples):
            by_prompt.setdefault(example['prompt'], []).append(i)
        prompts = list(by_prompt)
        rng.shuffle(prompts)
        held_out = set()
        for prompt in prompts:
            if len(held_out) >= count:
                break
            held_out.update(by_prompt[prompt])
    train = [example for i, example in enumerate(examples) if i not in held_out]
    return train, [examples[i] for i in sorted(held_out)]


def setup_model_and_tokenizer(model_key, task, full_precision=False):
    model_name = MODELS[model_key]
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if not uses_lora(model_key):
        model = AutoModelForCausalLM.from_pretrained(model_name)
        tokenizer.pad_token = tokenizer.eos_token
        return model, tokenizer

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantized = is_quantized(model_key) and not full_precision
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


def tokenize(examples, tokenizer, max_length):
    tokenized = tokenizer(examples['text'], truncation=True, max_length=max_length)
    prompt_lengths = [len(ids) for ids in tokenizer(examples['prompt'])['input_ids']]
    return {'input_ids': tokenized['input_ids'], 'prompt_length': prompt_lengths}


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
        # Validation loss at every checkpoint decides the best model and when training has plateaued
        eval_strategy='steps',
        eval_steps=args.save_steps,
        per_device_eval_batch_size=4,
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',
        greater_is_better=False,
        report_to='wandb' if args.wandb else 'none',
        run_name=f'{model_key}-{task}',
        max_steps=args.max_steps,
        remove_unused_columns=False,
        # Batches of similar length waste little on padding: 1% extra tokens instead of 19% at batch size 2
        train_sampling_strategy='group_by_length',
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
    if args.batch_size:
        batch_size, gradient_accumulation_steps = args.batch_size, args.gradient_accumulation_steps
    return TrainingArguments(
        **common,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        weight_decay=0.01,
        logging_steps=50,
        save_total_limit=3,
        dataloader_pin_memory=False,
        gradient_checkpointing=False,
        fp16=True,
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
                        help='descriptions (unconditional) or reviews (conditioned on a cover caption)')
    parser.add_argument('--dataset', help='Dataset JSONL file (default: the dataset of the task)')
    parser.add_argument('--epochs', type=int, default=3, help='Number of training epochs')
    parser.add_argument('--max-steps', type=int, default=-1, help='Stop after this many steps; -1 trains for --epochs')
    parser.add_argument('--max-length', type=int, default=512, help='Maximum sequence length in tokens')
    parser.add_argument('--drop-long', action='store_true',
                        help='Leave out examples that do not fit --max-length instead of cutting them off')
    parser.add_argument('--save-steps', type=int, default=500, help='Steps between checkpoint saves')
    parser.add_argument('--output-dir', help='Output directory (default: <model>_<task>_finetuned in the repo)')
    parser.add_argument('--batch-size', type=int,
                        help='LoRA models: examples per step (default: what fits a 12 GB GPU for the model)')
    parser.add_argument('--gradient-accumulation-steps', type=int, default=1,
                        help='LoRA models: steps accumulated per optimizer step when --batch-size is given')
    parser.add_argument('--full-precision', action='store_true',
                        help='LoRA models: load the base model in 16-bit instead of 4-bit, for a GPU with room')
    parser.add_argument('--eval-examples', type=int, default=1000,
                        help='Examples held out for the validation loss computed at every checkpoint')
    parser.add_argument('--patience', type=int, default=3,
                        help='Stop after this many checkpoints in a row without the validation loss improving')
    parser.add_argument('--min-improvement', type=float, default=0.002,
                        help='Smallest drop in validation loss that counts as improving')
    parser.add_argument('--wandb', action='store_true', help='Log to wandb (project AIAlbumGenerator unless WANDB_PROJECT is set)')
    parser.add_argument('--no-samples', action='store_true', help='Do not generate a sample at each checkpoint')
    args = parser.parse_args()

    dataset_path = args.dataset or DEFAULT_DATASETS[args.task]
    output_dir = config.ROOT / f"{args.model.replace('-', '_')}_{args.task}_finetuned"
    if args.output_dir:
        output_dir = config.ROOT / args.output_dir
    print(f'Model: {args.model}\nTask: {args.task}\nDataset: {dataset_path}\nOutput: {output_dir}\nEpochs: {args.epochs}')

    model, tokenizer = setup_model_and_tokenizer(args.model, args.task, args.full_precision)

    train_examples, validation_examples = split_validation(
        load_examples(dataset_path, args.task, tokenizer.eos_token), args.task, args.eval_examples)
    print(f'Loaded {len(train_examples)} training and {len(validation_examples)} validation examples')

    def tokenized(examples):
        dataset = Dataset.from_list(examples)
        dataset = dataset.map(lambda batch: tokenize(batch, tokenizer, args.max_length), batched=True,
                              remove_columns=dataset.column_names)
        if args.drop_long:
            # A cut-off example has lost its end-of-text token
            kept = dataset.filter(lambda example: len(example['input_ids']) < args.max_length)
            print(f'Left out {len(dataset) - len(kept)} of {len(dataset)} examples longer than {args.max_length} tokens')
            dataset = kept
        return dataset

    if args.wandb:
        os.environ.setdefault('WANDB_PROJECT', 'AIAlbumGenerator')
    callbacks = [EarlyStoppingCallback(early_stopping_patience=args.patience,
                                       early_stopping_threshold=args.min_improvement)]
    if not args.no_samples:
        callbacks.append(SampleGenerationCallback(tokenizer, args.task))

    trainer = Trainer(
        model=model,
        args=training_arguments(args.model, args.task, str(output_dir), args),
        data_collator=CausalLMCollator(tokenizer, pad_to_multiple_of=8 if uses_lora(args.model) else None),
        train_dataset=tokenized(train_examples),
        eval_dataset=tokenized(validation_examples),
        callbacks=callbacks,
    )

    checkpoint = latest_checkpoint(output_dir)
    if checkpoint:
        print(f'Resuming from checkpoint: {checkpoint}')
    trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)

    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    state = trainer.state
    stopped_early = state.global_step < state.max_steps
    print(f"{'Stopped on a plateau' if stopped_early else 'Training completed'} at step {state.global_step} of "
          f'{state.max_steps}. Best validation loss {state.best_metric:.4f} at {state.best_model_checkpoint}; '
          f'that model is saved to {output_dir}')


if __name__ == '__main__':
    main()
