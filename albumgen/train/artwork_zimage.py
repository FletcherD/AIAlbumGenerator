"""Train an album cover LoRA on Z-Image.

The training step (flow matching on the Z-Image transformer) follows diffusers'
examples/dreambooth/train_dreambooth_lora_z_image.py. That script loads and transforms a whole
dataset in memory, which suits a handful of DreamBooth images but not 100k covers, so the data
side here streams instead: covers are read from the manifest, cropped and resized in DataLoader
workers, and encoded by the VAE and text encoder on the GPU as each batch arrives.

Meant for a rented GPU with 24 GB or more. Run it with --max-train-steps 20 first: it prints the
measured speed and the projected time per epoch.
"""
import argparse
import copy
import json
import os
import random
import shutil
import time
from pathlib import Path

import torch
from diffusers import (
    ZImagePipeline,
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    _collate_lora_metadata,
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)
from diffusers.utils import convert_unet_state_dict_to_peft
from peft import LoraConfig, prepare_model_for_kbit_training, set_peft_model_state_dict
from peft.utils import get_peft_model_state_dict
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as TF
from tqdm import tqdm

from albumgen import config, zimage
from albumgen.release_format import cover_caption

LORA_TARGET_MODULES = ['to_k', 'to_q', 'to_v', 'to_out.0']
# Imaginary albums, as the bot would ask for them
SAMPLE_PROMPTS = [
    cover_caption('Pachino Veloso', 'Vampiro', 'Latin, Boogaloo, Merengue', 1972),
    cover_caption('The Jellied Devils', 'What Ever You Want', 'Rock, Indie Rock, Alternative Rock', 2012),
    cover_caption('Rydz', 'Night Shift', 'Electronic, House, Techno', 1999),
]
TRAINING_STATE_FILE = 'training_state.pt'


class CoverDataset(Dataset):
    """Covers from a manifest, centre-cropped to a square and resized as they are read."""

    def __init__(self, manifest_path, image_dir, resolution, only_present=False):
        with open(manifest_path, encoding='utf-8') as f:
            self.covers = [json.loads(line) for line in f]
        self.image_dir = Path(image_dir)
        if only_present:
            present = set(os.listdir(self.image_dir))
            listed = len(self.covers)
            self.covers = [cover for cover in self.covers if cover['file_name'] in present]
            print(f'{len(self.covers)} of {listed} covers in the manifest are present in {self.image_dir}')
        self.resolution = resolution

    def __len__(self):
        return len(self.covers)

    def __getitem__(self, index):
        cover = self.covers[index]
        image = Image.open(self.image_dir / cover['file_name']).convert('RGB')
        image = TF.center_crop(image, min(image.size))
        image = TF.resize(image, [self.resolution, self.resolution], interpolation=TF.InterpolationMode.LANCZOS)
        return {'pixel_values': TF.normalize(TF.to_tensor(image), [0.5], [0.5]), 'text': cover['text']}


def collate(examples):
    return {'pixel_values': torch.stack([example['pixel_values'] for example in examples]),
            'texts': [example['text'] for example in examples]}


def load_models(args):
    """Scheduler for training noise, and a pipeline whose transformer carries the trainable LoRA."""
    pipeline = zimage.load_pipeline(args.base_model, args.quantize)
    transformer = pipeline.transformer
    if args.quantize:
        transformer = pipeline.transformer = prepare_model_for_kbit_training(transformer,
                                                                            use_gradient_checkpointing=False)
    for model in (pipeline.vae, transformer, pipeline.text_encoder):
        model.requires_grad_(False)
    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    transformer.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.lora_alpha, init_lora_weights='gaussian',
                                       target_modules=LORA_TARGET_MODULES))
    return copy.deepcopy(pipeline.scheduler), pipeline


def training_loss(batch, scheduler, pipeline, args, device):
    """Flow matching loss for one batch, as in diffusers' Z-Image LoRA example."""
    vae, transformer = pipeline.vae, pipeline.transformer
    with torch.no_grad():
        # Training some steps without a caption keeps the unconditioned prediction that guidance relies on
        texts = ['' if random.random() < args.caption_dropout else text for text in batch['texts']]
        prompt_embeds, _ = pipeline.encode_prompt(prompt=texts, device=device,
                                                  do_classifier_free_guidance=False,
                                                  max_sequence_length=args.max_sequence_length)
        pixel_values = batch['pixel_values'].to(device, vae.dtype, non_blocking=True)
        latents = vae.encode(pixel_values).latent_dist.mode()
        latents = (latents - vae.config.shift_factor) * vae.config.scaling_factor

    noise = torch.randn_like(latents)
    u = compute_density_for_timestep_sampling(weighting_scheme='none', batch_size=latents.shape[0])
    indices = (u * scheduler.config.num_train_timesteps).long()
    timesteps = scheduler.timesteps[indices].to(device)
    sigmas = scheduler.sigmas[indices].to(device, latents.dtype).view(-1, 1, 1, 1)
    noisy_latents = (1.0 - sigmas) * latents + sigmas * noise

    # The transformer takes a list of (C, 1, H, W) latents and a time that runs from 0 (noise) to 1 (image)
    prediction = transformer(list(noisy_latents.unsqueeze(2).unbind(dim=0)), (1000 - timesteps) / 1000,
                             prompt_embeds, return_dict=False)[0]
    prediction = -torch.stack(prediction, dim=0).squeeze(2)

    weighting = compute_loss_weighting_for_sd3(weighting_scheme='none', sigmas=sigmas)
    target = noise - latents
    return (weighting.float() * (prediction.float() - target.float()) ** 2).mean()


def save_checkpoint(output_dir, step, transformer, optimizer, lr_scheduler, keep):
    checkpoint_dir = output_dir / f'checkpoint-{step}'
    ZImagePipeline.save_lora_weights(checkpoint_dir, transformer_lora_layers=get_peft_model_state_dict(transformer),
                                     **_collate_lora_metadata({'transformer': transformer}))
    torch.save({'step': step, 'optimizer': optimizer.state_dict(), 'lr_scheduler': lr_scheduler.state_dict()},
               checkpoint_dir / TRAINING_STATE_FILE)
    for old in sorted(output_dir.glob('checkpoint-*'), key=lambda path: int(path.name.split('-')[1]))[:-keep]:
        shutil.rmtree(old)
    return checkpoint_dir


def load_checkpoint(checkpoint_dir, transformer, optimizer, lr_scheduler):
    """Restore LoRA weights and optimizer state. Returns the step the checkpoint was saved at."""
    lora_state = ZImagePipeline.lora_state_dict(checkpoint_dir)
    lora_state = convert_unet_state_dict_to_peft(
        {key.removeprefix('transformer.'): value for key, value in lora_state.items()})
    incompatible = set_peft_model_state_dict(transformer, lora_state, adapter_name='default')
    if incompatible.unexpected_keys:
        raise RuntimeError(f'Checkpoint has LoRA keys the model lacks: {incompatible.unexpected_keys[:5]}')
    state = torch.load(checkpoint_dir / TRAINING_STATE_FILE, weights_only=True)
    optimizer.load_state_dict(state['optimizer'])
    lr_scheduler.load_state_dict(state['lr_scheduler'])
    return state['step']


def save_samples(pipeline, args, sample_dir, step):
    pipeline.transformer.eval()
    sample_dir.mkdir(parents=True, exist_ok=True)
    for number, prompt in enumerate(args.sample_prompt or SAMPLE_PROMPTS, 1):
        zimage.render(pipeline, prompt, args.resolution, args.sample_steps).save(
            sample_dir / f'step-{step:06d}-{number}.png')
    pipeline.transformer.train()


def main():
    parser = argparse.ArgumentParser(description='Train an album cover LoRA on Z-Image',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--base-model', default=config.ZIMAGE_BASE, help='Z-Image model to fine-tune')
    parser.add_argument('--manifest', default=config.COVER_MANIFEST, help='Manifest from albumgen.build.cover_manifest')
    parser.add_argument('--image-dir', default=config.RAW_IMAGE_DIR, help='Directory holding the raw covers')
    parser.add_argument('--output-dir', type=Path, default=config.ZIMAGE_LORA_DIR, help='Where checkpoints go')
    parser.add_argument('--resolution', type=int, default=512,
                        help='Training resolution; the raw covers are at most 600px, so going higher only upscales')
    parser.add_argument('--batch-size', type=int, default=4, help='Covers per forward pass')
    parser.add_argument('--gradient-accumulation-steps', type=int, default=1, help='Forward passes per optimizer step')
    parser.add_argument('--epochs', type=float, default=1.0, help='Passes over the dataset')
    parser.add_argument('--max-train-steps', type=int, help='Stop after this many optimizer steps (overrides --epochs)')
    parser.add_argument('--learning-rate', type=float, default=1e-4, help='AdamW learning rate')
    parser.add_argument('--lr-scheduler', default='constant_with_warmup', help='Learning rate schedule (diffusers name)')
    parser.add_argument('--lr-warmup-steps', type=int, default=100, help='Warmup steps')
    parser.add_argument('--rank', type=int, default=16, help='LoRA rank')
    parser.add_argument('--lora-alpha', type=int, default=16, help='LoRA alpha')
    parser.add_argument('--max-sequence-length', type=int, default=256, help='Caption token limit')
    parser.add_argument('--caption-dropout', type=float, default=0.1, help='Share of covers trained without their caption')
    parser.add_argument('--checkpointing-steps', type=int, default=500, help='Steps between checkpoints and samples')
    parser.add_argument('--checkpoints-total-limit', type=int, default=3, help='Checkpoints to keep')
    parser.add_argument('--sample-prompt', action='append',
                        help='Prompt rendered at each checkpoint; repeat for several (default: three imaginary albums)')
    parser.add_argument('--sample-steps', type=int, default=28, help='Inference steps for the sample')
    parser.add_argument('--dataloader-workers', type=int, default=8, help='Processes decoding and resizing covers')
    parser.add_argument('--gradient-checkpointing', action='store_true', help='Trade speed for less GPU memory')
    parser.add_argument('--quantize', action='store_true',
                        help='Load the transformer and text encoder 4-bit (for GPUs under 24 GB)')
    parser.add_argument('--only-present', action='store_true',
                        help='Train on the manifest covers that are in --image-dir now, e.g. while an upload is still running')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cuda')
    dtype = zimage.DTYPE

    dataset = CoverDataset(args.manifest, args.image_dir, args.resolution, args.only_present)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=collate,
                            num_workers=args.dataloader_workers, pin_memory=True,
                            persistent_workers=args.dataloader_workers > 0)
    steps_per_epoch = len(dataloader) // args.gradient_accumulation_steps
    total_steps = args.max_train_steps or int(args.epochs * steps_per_epoch)
    covers_per_step = args.batch_size * args.gradient_accumulation_steps
    print(f'{len(dataset)} covers, {covers_per_step} per step, {steps_per_epoch} steps per epoch, '
          f'training {total_steps} steps')

    scheduler, pipeline = load_models(args)
    transformer = pipeline.transformer
    lora_parameters = [parameter for parameter in transformer.parameters() if parameter.requires_grad]
    print(f'{sum(parameter.numel() for parameter in lora_parameters) / 1e6:.1f}M trainable LoRA parameters')
    optimizer = torch.optim.AdamW(lora_parameters, lr=args.learning_rate, weight_decay=1e-4)
    lr_scheduler = get_scheduler(args.lr_scheduler, optimizer=optimizer, num_warmup_steps=args.lr_warmup_steps,
                                 num_training_steps=total_steps)

    step, covers_per_second = 0, None
    checkpoints = sorted(args.output_dir.glob('checkpoint-*'), key=lambda path: int(path.name.split('-')[1]))
    if checkpoints:
        step = load_checkpoint(checkpoints[-1], transformer, optimizer, lr_scheduler)
        print(f'Resumed from {checkpoints[-1]}')

    transformer.train()
    progress = tqdm(total=total_steps, initial=step, desc='Training', unit='step')
    training_seconds, timed_steps, warmed_up = 0.0, 0, False
    batches = (batch for _ in iter(int, 1) for batch in dataloader)
    while step < total_steps:
        step_started = time.time()
        for _ in range(args.gradient_accumulation_steps):
            with torch.autocast(device.type, dtype=dtype):
                loss = training_loss(next(batches), scheduler, pipeline, args, device)
            (loss / args.gradient_accumulation_steps).backward()
        torch.nn.utils.clip_grad_norm_(lora_parameters, 1.0)
        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1

        # Speed excludes the first step (warm-up) and the time spent saving checkpoints and samples
        if warmed_up:
            training_seconds += time.time() - step_started
            timed_steps += 1
            covers_per_second = timed_steps * covers_per_step / training_seconds
        warmed_up = True
        progress.update(1)
        progress.set_postfix(loss=f'{loss.item():.4f}', covers_per_s=f'{covers_per_second:.2f}' if covers_per_second else '-',
                             gpu_gb=f'{torch.cuda.max_memory_allocated() / 2**30:.1f}')

        if step % args.checkpointing_steps == 0 or step == total_steps:
            checkpoint_dir = save_checkpoint(args.output_dir, step, transformer, optimizer, lr_scheduler,
                                             args.checkpoints_total_limit)
            save_samples(pipeline, args, args.output_dir / 'samples', step)
            tqdm.write(f'Saved {checkpoint_dir} and samples')
    progress.close()

    if covers_per_second:
        print(f'Measured {covers_per_second:.2f} covers/s, peak GPU memory '
              f'{torch.cuda.max_memory_allocated() / 2**30:.1f} GB. '
              f'One epoch over {len(dataset)} covers would take {len(dataset) / covers_per_second / 3600:.1f} hours.')


if __name__ == '__main__':
    main()
