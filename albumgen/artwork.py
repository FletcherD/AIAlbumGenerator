"""Album artwork from Stable Diffusion 1.5 with the album cover LoRA."""
import argparse

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

from albumgen import config

LORA_WEIGHTS_FILE = 'pytorch_lora_weights.safetensors'
EXAMPLE_PROMPT = ("Disco, Funk, Synth-pop, Electro album by Daft Punk titled 'Random Access Memories' "
                  "from 2013, tracks include Get Lucky, Doin' It Right, Lose Yourself To Dance")


def latest_checkpoint():
    checkpoints = config.ARTWORK_LORA_DIR.glob('checkpoint-*')
    return max(checkpoints, key=lambda path: int(path.name.split('-')[1]))


def generate_artwork(prompt, checkpoint=None):
    """Render prompt to a PIL image, using the latest LoRA checkpoint unless one is given."""
    pipe = StableDiffusionPipeline.from_pretrained(config.STABLE_DIFFUSION_BASE, torch_dtype=torch.float16)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(checkpoint or latest_checkpoint(), weight_name=LORA_WEIGHTS_FILE)
    pipe.to('cuda')
    return pipe(prompt, num_inference_steps=25, guidance_scale=7.5,
                cross_attention_kwargs={'scale': 1.0}).images[0]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Render one album cover from a prompt',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--prompt', default=EXAMPLE_PROMPT, help='Image prompt')
    parser.add_argument('--checkpoint', help=f'LoRA checkpoint directory (default: latest in {config.ARTWORK_LORA_DIR})')
    parser.add_argument('--output', default='LoRATest.png', help='Where to save the image')
    args = parser.parse_args()

    generate_artwork(args.prompt, args.checkpoint).save(args.output)
    print(f'Saved {args.output}')
