"""Album artwork: Stable Diffusion 1.5 with the album cover LoRA (what the bot uses), or Z-Image."""
import argparse
from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

from albumgen import config

LORA_WEIGHTS_FILE = 'pytorch_lora_weights.safetensors'
EXAMPLE_PROMPT = ("Disco, Funk, Synth-pop, Electro album by Daft Punk titled 'Random Access Memories' "
                  "from 2013, tracks include Get Lucky, Doin' It Right, Lose Yourself To Dance")


def latest_checkpoint(lora_dir):
    checkpoints = Path(lora_dir).glob('checkpoint-*')
    return max(checkpoints, key=lambda path: int(path.name.split('-')[1]))


def load_sd15(checkpoint=None):
    """Stable Diffusion 1.5 with the cover LoRA, the latest checkpoint unless one is given."""
    pipe = StableDiffusionPipeline.from_pretrained(config.STABLE_DIFFUSION_BASE, dtype=torch.float16)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.load_lora_weights(checkpoint or latest_checkpoint(config.ARTWORK_LORA_DIR), weight_name=LORA_WEIGHTS_FILE)
    return pipe.to('cuda')


def render_sd15(pipe, prompt, seed=None):
    generator = None if seed is None else torch.Generator('cuda').manual_seed(seed)
    return pipe(prompt, num_inference_steps=25, guidance_scale=7.5, cross_attention_kwargs={'scale': 1.0},
                generator=generator).images[0]


def generate_artwork(prompt):
    """Render prompt to a PIL image with the model the bot uses."""
    return render_sd15(load_sd15(), prompt)


def main():
    parser = argparse.ArgumentParser(description='Render album covers from prompts, for looking at a model',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--model', choices=['sd15', 'zimage'], default='sd15', help='Which image model to render with')
    parser.add_argument('--prompt', action='append', help='Image prompt; repeat for several (default: one example)')
    parser.add_argument('--prompts-file', help='File with one image prompt per line')
    parser.add_argument('--lora', help='LoRA checkpoint directory (default: the latest for sd15, none for zimage)')
    parser.add_argument('--output-dir', type=Path, default=Path('cover_samples'), help='Where the images go')
    parser.add_argument('--resolution', type=int, default=512, help='Image size in pixels (zimage only)')
    parser.add_argument('--steps', type=int, default=30, help='Inference steps (zimage only)')
    parser.add_argument('--seed', type=int, default=0, help='Random seed, the same for every prompt')
    parser.add_argument('--no-quantize', action='store_true', help='Load Z-Image unquantized (needs 24 GB or more)')
    args = parser.parse_args()

    prompts = list(args.prompt or [])
    if args.prompts_file:
        with open(args.prompts_file, encoding='utf-8') as f:
            prompts += [line.strip() for line in f if line.strip()]
    prompts = prompts or [EXAMPLE_PROMPT]

    if args.model == 'sd15':
        pipe = load_sd15(args.lora)
    else:
        from albumgen import zimage
        pipe = zimage.load_pipeline(config.ZIMAGE_BASE, quantize=not args.no_quantize)
        if args.lora:
            pipe.load_lora_weights(args.lora, weight_name=LORA_WEIGHTS_FILE)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for number, prompt in enumerate(prompts, 1):
        if args.model == 'sd15':
            image = render_sd15(pipe, prompt, args.seed)
        else:
            image = zimage.render(pipe, prompt, args.resolution, args.steps, seed=args.seed)
        path = args.output_dir / f'{number:02d}.png'
        image.save(path)
        print(f'{path}: {prompt}')


if __name__ == '__main__':
    main()
