"""Loading Z-Image, shared by cover generation and LoRA training."""
import torch
from diffusers import (
    AutoencoderKL,
    BitsAndBytesConfig,
    FlowMatchEulerDiscreteScheduler,
    ZImagePipeline,
    ZImageTransformer2DModel,
)
from transformers import BitsAndBytesConfig as TextEncoderBitsAndBytesConfig
from transformers import Qwen2Tokenizer, Qwen3Model

DTYPE = torch.bfloat16


def load_pipeline(base_model, quantize, device='cuda'):
    """A ZImagePipeline with every component on the GPU.

    quantize loads the transformer and text encoder 4-bit, which is what fits a 12 GB card
    (about 7 GB in use at 512px). Unquantized needs 24 GB or more.
    """
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(base_model, subfolder='scheduler')
    vae = AutoencoderKL.from_pretrained(base_model, subfolder='vae').to(device, DTYPE)
    tokenizer = Qwen2Tokenizer.from_pretrained(base_model, subfolder='tokenizer')
    if quantize:
        quantization = dict(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=DTYPE)
        transformer = ZImageTransformer2DModel.from_pretrained(
            base_model, subfolder='transformer', quantization_config=BitsAndBytesConfig(**quantization),
            torch_dtype=DTYPE)
        text_encoder = Qwen3Model.from_pretrained(
            base_model, subfolder='text_encoder', quantization_config=TextEncoderBitsAndBytesConfig(**quantization))
    else:
        transformer = ZImageTransformer2DModel.from_pretrained(
            base_model, subfolder='transformer', torch_dtype=DTYPE).to(device)
        text_encoder = Qwen3Model.from_pretrained(base_model, subfolder='text_encoder', dtype=DTYPE).to(device)

    pipeline = ZImagePipeline(scheduler=scheduler, vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
                              transformer=transformer)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def render(pipeline, prompt, resolution=512, steps=30, guidance_scale=4.0, seed=0):
    """Render prompt to a square PIL image."""
    with torch.no_grad(), torch.autocast('cuda', dtype=DTYPE):
        return pipeline(prompt=prompt, height=resolution, width=resolution, num_inference_steps=steps,
                        guidance_scale=guidance_scale,
                        generator=torch.Generator('cuda').manual_seed(seed)).images[0]
