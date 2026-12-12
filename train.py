#!/usr/bin/env python3
"""
Unified training script for language models on album datasets
Supports GPT-2 and Mistral-7B models for descriptions and reviews
"""

import argparse
import json
import os
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    GPT2LMHeadModel, 
    GPT2Tokenizer,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)

# Try to import optional dependencies
try:
    from peft import LoraConfig, get_peft_model, TaskType
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False
    print("Warning: PEFT not available. Mistral models will not be supported without QLoRA.")

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available. Sample logging to wandb will be skipped.")


class SampleGenerationCallback(TrainerCallback):
    """Callback to generate and log samples during training"""
    
    def __init__(self, tokenizer, task="descriptions", num_samples=3, max_length=256):
        self.tokenizer = tokenizer
        self.task = task
        self.num_samples = num_samples
        self.max_length = max_length
        
        if task == "descriptions":
            # Unconditional generation prompts
            self.sample_prompts = [
                "Artist:",
            ]
        elif task == "reviews":
            # Conditional generation prompts for reviews
            self.sample_prompts = [
                "<|album|>Artist: Radiohead\nTitle: OK Computer\nGenre: Alternative Rock\nYear: 1997<|review|>",
            ]
    
    def on_save(self, args, state, control, model=None, **kwargs):
        """Generate samples when checkpoints are saved"""
        if model is None:
            return
            
        model.eval()
        device = next(model.parameters()).device
        
        samples = []
        
        # Generate samples for each prompt
        for i, prompt in enumerate(self.sample_prompts):
            try:
                input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(device)
                attention_mask = torch.ones_like(input_ids)
                
                with torch.no_grad():
                    output = model.generate(
                        input_ids,
                        attention_mask=attention_mask,
                        max_length=input_ids.shape[1] + self.max_length,
                        num_return_sequences=1,
                        temperature=0.8,
                        do_sample=True,
                        pad_token_id=self.tokenizer.eos_token_id,
                        eos_token_id=self.tokenizer.eos_token_id
                    )
                    
                    generated_text = self.tokenizer.decode(output[0], skip_special_tokens=False)
                    
                    if self.task == "reviews":
                        # Split at the review token to show just the generated review
                        if "<|review|>" in generated_text:
                            review_part = generated_text.split("<|review|>")[-1]
                            if "<|endoftext|>" in review_part:
                                review_part = review_part.split("<|endoftext|>")[0]
                            samples.append({
                                "prompt": prompt.split("<|review|>")[0].replace("<|album|>", "").strip(),
                                "generated": review_part.strip()
                            })
                        else:
                            samples.append({
                                "prompt": prompt,
                                "generated": generated_text
                            })
                    else:
                        # For descriptions, just clean up the output
                        if "<|endoftext|>" in generated_text:
                            generated_text = generated_text.split("<|endoftext|>")[0]
                        samples.append({
                            "prompt": prompt,
                            "generated": generated_text
                        })
                        
            except Exception as e:
                print(f"Error generating sample {i}: {e}")
                continue
        
        # Log to wandb if available
        if WANDB_AVAILABLE and wandb.run is not None:
            log_data = {"step": state.global_step}
            
            # Create a formatted table for wandb
            sample_table = []
            for i, sample in enumerate(samples):
                sample_table.append([
                    f"Sample {i+1}",
                    sample["prompt"],
                    sample["generated"]
                ])
            
            if sample_table:
                table = wandb.Table(
                    columns=["Sample", "Input", "Generated Output"],
                    data=sample_table
                )
                log_data["generated_samples"] = table
                
                # Also log individual samples as text
                for i, sample in enumerate(samples):
                    log_data[f"sample_{i+1}_prompt"] = sample["prompt"]
                    log_data[f"sample_{i+1}_generated"] = sample["generated"]
            
            wandb.log(log_data)
        
        # Print samples to console
        print(f"\n{'='*60}")
        print(f"GENERATED SAMPLES AT STEP {state.global_step}")
        print(f"{'='*60}")
        
        for i, sample in enumerate(samples):
            print(f"\n--- Sample {i+1} ---")
            print(f"Input: {sample['prompt']}")
            print(f"Generated: {sample['generated']}")
        
        print(f"{'='*60}\n")
        
        model.train()


class ModelConfig:
    """Configuration class for different model types"""
    
    GPT2_MODELS = {
        "gpt2": "gpt2",
        "gpt2-medium": "gpt2-medium", 
        "gpt2-large": "gpt2-large",
        "gpt2-xl": "gpt2-xl"
    }
    
    MISTRAL_MODELS = {
        "mistral-7b": "mistralai/Mistral-7B-v0.1",
        "mistral-7b-instruct": "mistralai/Mistral-7B-Instruct-v0.1"
    }
    
    QWEN_MODELS = {
        "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B",
        "qwen2.5-3b": "Qwen/Qwen2.5-3B", 
        "qwen2.5-7b": "Qwen/Qwen2.5-7B",
        "qwen2.5-1.5b-instruct": "Qwen/Qwen2.5-1.5B-Instruct",
        "qwen2.5-3b-instruct": "Qwen/Qwen2.5-3B-Instruct",
        "qwen2.5-7b-instruct": "Qwen/Qwen2.5-7B-Instruct",
        "qwen3-4b": "Qwen/Qwen3-4B",
        "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    }
    
    @classmethod
    def get_model_name(cls, model_key):
        """Get the actual model name from a key"""
        if model_key in cls.GPT2_MODELS:
            return cls.GPT2_MODELS[model_key]
        elif model_key in cls.MISTRAL_MODELS:
            return cls.MISTRAL_MODELS[model_key]
        elif model_key in cls.QWEN_MODELS:
            return cls.QWEN_MODELS[model_key]
        else:
            raise ValueError(f"Unknown model: {model_key}")
    
    @classmethod
    def is_mistral(cls, model_key):
        """Check if model is a Mistral model"""
        return model_key in cls.MISTRAL_MODELS
    
    @classmethod
    def is_qwen(cls, model_key):
        """Check if model is a Qwen model"""
        return model_key in cls.QWEN_MODELS
    
    @classmethod
    def is_gpt2(cls, model_key):
        """Check if model is a GPT-2 model"""
        return model_key in cls.GPT2_MODELS
    
    @classmethod
    def needs_peft(cls, model_key):
        """Check if model needs PEFT/LoRA (for larger models)"""
        # if '1.5b' in model_key or '1.7b' in model_key:
        #     return False
        return cls.is_mistral(model_key) or cls.is_qwen(model_key)


def load_dataset_descriptions(file_path):
    """Load JSONL dataset for unconditional generation (descriptions)"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line.strip())
            if 'text' in item and item['text'].strip():
                data.append({"text": item['text']})
    return data


def load_dataset_reviews(file_path):
    """Load JSONL dataset for conditional generation (reviews)"""
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            item = json.loads(line.strip())
            # Format as: Album description -> Review
            text = f"<|album|>{item['input']}<|review|>{item['output']}<|endoftext|>"
            data.append({"text": text})
    return data


def tokenize_function(examples, tokenizer, max_length=512, model_key="gpt2"):
    """Tokenize the dataset"""
    if ModelConfig.needs_peft(model_key):
        # For PEFT models (Mistral, Qwen) - use padding for batch efficiency
        tokenized = tokenizer(
            examples["text"],
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors=None
        )
        # For causal LM, labels are the same as input_ids
        tokenized["labels"] = tokenized["input_ids"][:]
        return tokenized
    else:
        # For GPT-2 models - no padding during tokenization
        return tokenizer(
            examples["text"], 
            truncation=True, 
            padding=False, 
            max_length=max_length,
            return_overflowing_tokens=False,
        )


def setup_model_and_tokenizer(model_key, task):
    """Setup model and tokenizer based on model type"""
    model_name = ModelConfig.get_model_name(model_key)
    
    if ModelConfig.is_gpt2(model_key):
        # GPT-2 setup
        tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        model = GPT2LMHeadModel.from_pretrained(model_name)
        
        if task == "reviews":
            # Add special tokens for reviews
            special_tokens = {
                "additional_special_tokens": ["<|album|>", "<|review|>"]
            }
            tokenizer.add_special_tokens(special_tokens)
            model.resize_token_embeddings(len(tokenizer))
        
        tokenizer.pad_token = tokenizer.eos_token
        
        return model, tokenizer, None
        
    elif ModelConfig.needs_peft(model_key):
        if not PEFT_AVAILABLE:
            raise RuntimeError(f"PEFT is required for {model_key} but not available")
        
        # Determine if we need quantization based on model size
        # Only use quantization for 7B+ models to save memory
        needs_quantization = "7b" in model_key or "4b" in model_key or "large" in model_key

        if needs_quantization:
            # Use QLoRA for larger models (7B+)
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            quantization_config = bnb_config
        else:
            # No quantization for smaller models (1.5B, 3B)
            quantization_config = None
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16 if not needs_quantization else None,
        )
        
        # LoRA configuration - adjust for different model architectures
        if ModelConfig.is_mistral(model_key):
            target_modules = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        elif ModelConfig.is_qwen(model_key):
            target_modules = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        else:
            target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]  # Default
        
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=16,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=target_modules,
        )
        
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        model.enable_input_require_grads()
        
        return model, tokenizer, lora_config
    
    else:
        raise ValueError(f"Unsupported model: {model_key}")


def get_training_args(model_key, task, output_dir, args):
    """Get training arguments based on model and task"""
    
    if ModelConfig.is_gpt2(model_key):
        if task == "descriptions":
            return TrainingArguments(
                output_dir=output_dir,
                overwrite_output_dir=False,
                num_train_epochs=args.epochs,
                per_device_train_batch_size=8,
                gradient_accumulation_steps=2,
                warmup_steps=100,
                logging_steps=100,
                save_steps=args.save_steps,
                save_strategy="steps",
                save_total_limit=5,
                dataloader_drop_last=True,
                fp16=torch.cuda.is_available(),
                report_to="wandb" if args.wandb else None,
            )
        else:  # reviews
            return TrainingArguments(
                output_dir=output_dir,
                overwrite_output_dir=False,
                num_train_epochs=args.epochs,
                per_device_train_batch_size=8,
                gradient_accumulation_steps=2,
                warmup_steps=100,
                logging_steps=100,
                save_steps=args.save_steps,
                save_strategy="steps",
                save_total_limit=5,
                dataloader_drop_last=True,
                fp16=torch.cuda.is_available(),
                report_to="wandb" if args.wandb else None,
            )
            
    elif ModelConfig.needs_peft(model_key):
        # Determine batch sizes based on model size and memory requirements
        if "1.5b" in model_key or "1.7b" in model_key:
            batch_size = 2 if task == "descriptions" else 2
            grad_accum = 4 if task == "descriptions" else 8
        elif "3b" in model_key:
            batch_size = 2 if task == "descriptions" else 1
            grad_accum = 8 if task == "descriptions" else 16
        elif "4b" in model_key:  # Qwen3-4B
            batch_size = 1 if task == "descriptions" else 1
            grad_accum = 8 if task == "descriptions" else 16
        else:  # 7B+ models
            batch_size = 2 if task == "descriptions" else 1
            grad_accum = 8 if task == "descriptions" else 16
        
        return TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            warmup_steps=100,
            weight_decay=0.01,
            logging_dir=f"{output_dir}/logs",
            logging_steps=50,
            save_steps=args.save_steps,
            save_strategy="steps",
            report_to="wandb" if args.wandb else None,
            dataloader_pin_memory=False,
            gradient_checkpointing=False,
            fp16=True,
            remove_unused_columns=False,
        )


def main():
    parser = argparse.ArgumentParser(description="Unified training script for album datasets")
    
    # Model selection
    parser.add_argument("--model", type=str, required=True,
                        choices=list(ModelConfig.GPT2_MODELS.keys()) + list(ModelConfig.MISTRAL_MODELS.keys()) + list(ModelConfig.QWEN_MODELS.keys()),
                        help="Model to use for training")
    
    # Task selection
    parser.add_argument("--task", type=str, required=True,
                        choices=["descriptions", "reviews"],
                        help="Task type: descriptions (unconditional) or reviews (conditional)")
    
    # Dataset
    parser.add_argument("--dataset", type=str,
                        help="Path to dataset JSONL file (auto-detected if not provided)")
    
    # Training parameters
    parser.add_argument("--epochs", type=int, default=3,
                        help="Number of training epochs")
    parser.add_argument("--max-length", type=int, default=512,
                        help="Maximum sequence length")
    parser.add_argument("--save-steps", type=int, default=500,
                        help="Steps between checkpoint saves")
    
    # Output
    parser.add_argument("--output-dir", type=str,
                        help="Output directory (auto-generated if not provided)")
    
    # Logging
    parser.add_argument("--wandb", action="store_true",
                        help="Enable wandb logging")
    parser.add_argument("--no-samples", action="store_true",
                        help="Disable sample generation during training")
    
    args = parser.parse_args()
    
    # Auto-detect dataset if not provided
    if args.dataset is None:
        if args.task == "descriptions":
            args.dataset = "albumDescriptionDataset.jsonl"
        else:  # reviews
            args.dataset = "albumReviewDataset.jsonl"
    
    # Auto-generate output directory if not provided
    if args.output_dir is None:
        model_name = args.model.replace("-", "_")
        args.output_dir = f"./{model_name}_{args.task}_finetuned"
    
    # Check dataset exists
    if not os.path.exists(args.dataset):
        print(f"Dataset file {args.dataset} not found!")
        if args.task == "descriptions":
            print("Please run createAlbumDescriptionDataset.py first.")
        else:
            print("Please run createAlbumReviewDataset.py first.")
        return
    
    print(f"Starting training:")
    print(f"  Model: {args.model}")
    print(f"  Task: {args.task}")
    print(f"  Dataset: {args.dataset}")
    print(f"  Output: {args.output_dir}")
    print(f"  Epochs: {args.epochs}")
    
    # Setup model and tokenizer
    print("Loading model and tokenizer...")
    model, tokenizer, lora_config = setup_model_and_tokenizer(args.model, args.task)
    
    # Load dataset
    print("Loading dataset...")
    if args.task == "descriptions":
        raw_dataset = load_dataset_descriptions(args.dataset)
    else:
        raw_dataset = load_dataset_reviews(args.dataset)
    
    print(f"Loaded {len(raw_dataset)} training examples")
    
    # Create dataset
    dataset = Dataset.from_list(raw_dataset)
    if args.task == "reviews":
        dataset = dataset.shuffle(seed=69)
    
    # Tokenize
    print("Tokenizing dataset...")
    tokenized_dataset = dataset.map(
        lambda examples: tokenize_function(examples, tokenizer, args.max_length, args.model),
        batched=True,
        remove_columns=dataset.column_names,
    )
    
    # Data collator
    if ModelConfig.needs_peft(args.model):
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
            pad_to_multiple_of=8,
        )
    else:
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
        )
    
    # Training arguments
    training_args = get_training_args(args.model, args.task, args.output_dir, args)
    
    # Setup callbacks
    callbacks = []
    if not args.no_samples:
        sample_callback = SampleGenerationCallback(tokenizer, args.task)
        callbacks.append(sample_callback)
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=tokenized_dataset,
        callbacks=callbacks,
    )
    
    # Check for existing checkpoints
    checkpoint_dir = None
    if os.path.exists(args.output_dir):
        checkpoints = [d for d in os.listdir(args.output_dir) if d.startswith("checkpoint-")]
        if checkpoints:
            checkpoints.sort(key=lambda x: int(x.split("-")[1]))
            latest_checkpoint = checkpoints[-1]
            checkpoint_dir = os.path.join(args.output_dir, latest_checkpoint)
            print(f"Found checkpoint: {checkpoint_dir}")
    
    # Start training
    print("Starting training...")
    if checkpoint_dir:
        print(f"Resuming from checkpoint: {checkpoint_dir}")
        trainer.train(resume_from_checkpoint=checkpoint_dir)
    else:
        print("Starting training from scratch")
        trainer.train()
    
    # Save final model
    print("Saving final model...")
    trainer.save_model()
    tokenizer.save_pretrained(args.output_dir)
    
    print(f"Training completed! Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()