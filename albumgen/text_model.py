"""Loading fine-tuned language models and sampling album descriptions and reviews from them."""
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ALBUM_TOKEN = '<|album|>'
REVIEW_TOKEN = '<|review|>'


def quantization_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def load_model(model_path):
    """Load a fine-tuned model and its tokenizer.

    A directory holding adapter_config.json is a LoRA adapter: its base model is loaded
    4-bit quantized and the adapter applied. Anything else is loaded as a full model.
    """
    model_path = Path(model_path)
    adapter_config = model_path / 'adapter_config.json'
    if adapter_config.exists():
        base_model_name = json.loads(adapter_config.read_text())['base_model_name_or_path']
        tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            quantization_config=quantization_config(),
            device_map='auto',
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(base_model, model_path)
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path)
        model.to('cuda' if torch.cuda.is_available() else 'cpu')

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    return model, tokenizer


def _sample(model, tokenizer, prompt, **generate_kwargs):
    """Sample continuations of prompt. Returns the generated token ids without the prompt."""
    inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            **generate_kwargs,
        )
    return outputs[:, inputs['input_ids'].shape[1]:]


def generate_description(model, tokenizer, prompt, temperature=1.0, max_new_tokens=256):
    """Sample one album description. prompt is the text after EOS that starts it (see config.DESCRIPTION_PROMPT)."""
    output = _sample(model, tokenizer, tokenizer.eos_token + prompt, max_new_tokens=max_new_tokens,
                     temperature=temperature)
    return prompt + tokenizer.decode(output[0], skip_special_tokens=True)


def generate_reviews(model, tokenizer, album_description, max_new_tokens=500, temperature=0.8, num_samples=1):
    """Sample reviews for an album description (the Artist/Title/Genre/Year text)."""
    prompt = f'{ALBUM_TOKEN}{album_description.strip()}{REVIEW_TOKEN}'
    outputs = _sample(model, tokenizer, prompt, max_new_tokens=max_new_tokens, temperature=temperature,
                      num_return_sequences=num_samples, repetition_penalty=1.1)
    return [tokenizer.decode(output, skip_special_tokens=True).strip() for output in outputs]
