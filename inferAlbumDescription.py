import transformers
import argparse
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

#modelPath = './finetuned'
modelPath = './mistral-descriptions-finetune-old/checkpoint-3750'  # Use checkpoint for memory efficiency

def inferAlbumDescription(tokenizer, model, temperature=1.0):
    """Generate album description using the loaded model"""
    prompt = tokenizer.eos_token + '\nArtist:'
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=200,
            temperature=temperature,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text

def load_quantized_model(model_path):
    """Load model with same quantization as training"""
    # Same quantization config as training
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    
    # Load base model name from adapter config
    import json
    with open(f"{model_path}/adapter_config.json", 'r') as f:
        config = json.load(f)
    base_model_name = config.get("base_model_name_or_path", "mistralai/Mistral-7B-v0.1")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load base model with quantization
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    
    # Load PEFT adapter
    model = PeftModel.from_pretrained(base_model, model_path)
    
    return model, tokenizer

if __name__ == '__main__':
    from generate import parseAlbumDescription, getAlbumImagePrompt

    parser = argparse.ArgumentParser(description='Infer album descriptions using LLM')
    parser.add_argument('--temperature', type=float, default=1.0, help='Temperature for text generation (default: 1.0)')
    args = parser.parse_args()

    # Load model with quantization
    print("Loading quantized model...")
    model, tokenizer = load_quantized_model(modelPath)
    model.eval()
    
    transformers.set_seed(int(time.time()))

    for i in range(10):
        releaseStr = inferAlbumDescription(tokenizer, model, temperature=args.temperature)
        print(releaseStr)
        try:
            parsedAlbum = parseAlbumDescription(releaseStr)
            imagePrompt = getAlbumImagePrompt(parsedAlbum)
            print(f"{imagePrompt}")
        except Exception as e:
            pass
