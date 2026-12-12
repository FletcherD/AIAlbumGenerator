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
import shutil
import time
from pathlib import Path

import torch
from diffusers import (
    AutoencoderKL,
    BitsAndBytesConfig,
    FlowMatchEulerDiscreteScheduler,
    ZImagePipeline,
    ZImageTransformer2DModel,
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
from transformers import BitsAndBytesConfig as TextEncoderBitsAndBytesConfig
from transformers import Qwen2Tokenizer, Qwen3Model

from albumgen import config
from albumgen.artwork import EXAMPLE_PROMPT

LORA_TARGET_MODULES = ['to_k', 'to_q', 'to_v', 'to_out.0']
TRAINING_STATE_FILE = 'training_state.pt'


class CoverDataset(Dataset):
    """Covers from a manifest, centre-cropped to a square and resized as they are read."""

    def __init__(self, manifest_path, image_dir, resolution):
        with open(manifest_path, encoding='utf-8') as f:
            self.covers = [json.loads(line) for line in f]
        self.image_dir = Path(image_dir)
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


def load_models(args, device, dtype):
    """Scheduler, VAE, LoRA-wrapped transformer and a text-encoding pipeline, all frozen but the LoRA."""
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(args.base_model, subfolder='scheduler')
    vae = AutoencoderKL.from_pretrained(args.base_model, subfolder='vae').to(device, dtype)
    tokenizer = Qwen2Tokenizer.from_pretrained(args.base_model, subfolder='tokenizer')

    if args.quantize:
        quantization = dict(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=dtype)
        transformer = ZImageTransformer2DModel.from_pretrained(
            args.base_model, subfolder='transformer', quantization_config=BitsAndBytesConfig(**quantization),
            torch_dtype=dtype)
        transformer = prepare_model_for_kbit_training(transformer, use_gradient_checkpointing=False)
        text_encoder = Qwen3Model.from_pretrained(
            args.base_model, subfolder='text_encoder',
            quantization_config=TextEncoderBitsAndBytesConfig(**quantization))
    else:
        transformer = ZImageTransformer2DModel.from_pretrained(
            args.base_model, subfolder='transformer', torch_dtype=dtype).to(device)
        text_encoder = Qwen3Model.from_pretrained(args.base_model, subfolder='text_encoder', dtype=dtype).to(device)

    for model in (vae, transformer, text_encoder):
        model.requires_grad_(False)
    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
    transformer.add_adapter(LoraConfig(r=args.rank, lora_alpha=args.lora_alpha, init_lora_weights='gaussian',
                                       target_modules=LORA_TARGET_MODULES))

    pipeline = ZImagePipeline(scheduler=copy.deepcopy(scheduler), vae=vae, text_encoder=text_encoder,
                              tokenizer=tokenizer, transformer=transformer)
    pipeline.set_progress_bar_config(disable=True)
    return scheduler, vae, transformer, pipeline


def training_loss(batch, scheduler, vae, transformer, pipeline, args, device):
    """Flow matching loss for one batch, as in diffusers' Z-Image LoRA example."""
    with torch.no_grad():
        prompt_embeds, _ = pipeline.encode_prompt(prompt=batch['texts'], device=device,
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


def save_sample(pipeline, transformer, args, device, path):
    transformer.eval()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
        image = pipeline(prompt=args.sample_prompt, height=args.resolution, width=args.resolution,
                         num_inference_steps=args.sample_steps, guidance_scale=4.0,
                         generator=torch.Generator(device).manual_seed(0)).images[0]
    transformer.train()
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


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
    parser.add_argument('--checkpointing-steps', type=int, default=500, help='Steps between checkpoints and samples')
    parser.add_argument('--checkpoints-total-limit', type=int, default=3, help='Checkpoints to keep')
    parser.add_argument('--sample-prompt', default=EXAMPLE_PROMPT, help='Prompt rendered at each checkpoint')
    parser.add_argument('--sample-steps', type=int, default=28, help='Inference steps for the sample')
    parser.add_argument('--dataloader-workers', type=int, default=8, help='Processes decoding and resizing covers')
    parser.add_argument('--gradient-checkpointing', action='store_true', help='Trade speed for less GPU memory')
    parser.add_argument('--quantize', action='store_true',
                        help='Load the transformer and text encoder 4-bit (for GPUs under 24 GB)')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device('cuda')
    dtype = torch.bfloat16

    dataset = CoverDataset(args.manifest, args.image_dir, args.resolution)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, collate_fn=collate,
                            num_workers=args.dataloader_workers, pin_memory=True,
                            persistent_workers=args.dataloader_workers > 0)
    steps_per_epoch = len(dataloader) // args.gradient_accumulation_steps
    total_steps = args.max_train_steps or int(args.epochs * steps_per_epoch)
    covers_per_step = args.batch_size * args.gradient_accumulation_steps
    print(f'{len(dataset)} covers, {covers_per_step} per step, {steps_per_epoch} steps per epoch, '
          f'training {total_steps} steps')

    scheduler, vae, transformer, pipeline = load_models(args, device, dtype)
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
                loss = training_loss(next(batches), scheduler, vae, transformer, pipeline, args, device)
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
            save_sample(pipeline, transformer, args, device, args.output_dir / 'samples' / f'step-{step}.png')
            tqdm.write(f'Saved {checkpoint_dir} and a sample')
    progress.close()

    if covers_per_second:
        print(f'Measured {covers_per_second:.2f} covers/s, peak GPU memory '
              f'{torch.cuda.max_memory_allocated() / 2**30:.1f} GB. '
              f'One epoch over {len(dataset)} covers would take {len(dataset) / covers_per_second / 3600:.1f} hours.')


if __name__ == '__main__':
    main()
