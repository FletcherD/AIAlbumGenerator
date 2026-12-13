# AIAlbumGenerator

Generates imaginary music albums and posts them to Twitter (https://x.com/postlyinterntnl):

1. A fine-tuned language model writes an album description (artist, title, genre, year, tracklist).
2. The description is rejected unless it parses, is English, and the artist is unknown or obscure on Discogs.
3. Stable Diffusion 1.5 with a LoRA trained on Discogs covers renders the artwork.
4. The image is trimmed and the album is tweeted.

A second, experimental line of work trains models to write a review for a given album.

## Where it lives

- Working copy: `mediacenter` (`media@192.168.1.120`), `/media/media/Storage/Media/discogs-gpt2`. RTX 3060 12 GB. All data and models are here and are git-ignored.
- Git remote: `git@github.com:FletcherD/AIAlbumGenerator.git`, branch `main`. Code only.
- Image dataset (outside the repo): `/media/media/Storage/Media/DiscogsImageDatasetRaw` (as scraped) and `/media/media/Storage/Media/DiscogsImageDataset` (512px padded squares + `metadata.csv`).

## Environment

`uv` project (`pyproject.toml`, `uv.lock`, Python 3.13). Everything runs from any directory as `uv run python -m albumgen.<module>`; every CLI has `--help`.

External programs: ImageMagick `convert` (trimming generated covers), `yt-dlp` (downloading cover images), and for LoRA training a clone of https://github.com/huggingface/diffusers in `./diffusers` (git-ignored).

Secrets are read from `.env` (git-ignored): `DISCOGS_TOKEN`, `TWITTER_API_KEY`, `TWITTER_API_SECRET`, `TWITTER_ACCESS_TOKEN`, `TWITTER_ACCESS_TOKEN_SECRET`, `TWITTER_BEARER_TOKEN`, `OPENAI_API_KEY`, and optionally `HF_TOKEN`. Importing `albumgen.discogs_api` fails without `DISCOGS_TOKEN`.

`.env` is loaded into the process environment, so an `HF_TOKEN` in it is sent with every Hugging Face request. An expired token makes every download fail with a 401 "Repository Not Found", even for public models. Leave it unset unless a gated model (e.g. Mistral) needs it.

## Checking that things work

There is no test suite. These exercise each part without touching the real datasets or tweeting:

```bash
uv run python -m albumgen.generate --dry-run                 # full pipeline, no tweet
uv run python -m albumgen.describe --count 3                 # description model only
uv run python -m albumgen.artwork --output /somewhere/x.png  # artwork only
uv run python -m albumgen.build.text_datasets --reviews pitchfork --limit 20000 \
    --description-output /somewhere/d.jsonl --review-output /somewhere/r.jsonl
uv run python -m albumgen.train.text --model gpt2 --task descriptions --dataset /somewhere/d.jsonl \
    --epochs 1 --output-dir /somewhere/out
```

Put scratch output on the Storage disk, not `/tmp`: on the server `/tmp` is a 7.6 GB RAM-backed tmpfs, and a few model checkpoints fill it.

## Structure

```
albumgen/
  config.py           every path and model location; nothing else hardcodes a path
  release_format.py   the text formats: Discogs release -> description, image prompt, description parser
  discogs_api.py      rate-limited Discogs API: get_release, search_releases, get_artist_popularity
  discogs_db.py       SQLite store of raw release JSON, table releases(id, jsonData)
  mard.py             loader for the MARD Amazon review dataset
  text_model.py       load_model (full model or LoRA adapter), generate_description, generate_reviews
  artwork.py          generate_artwork(prompt) with SD 1.5 + latest LoRA checkpoint; CLI renders covers for prompts with SD 1.5 or Z-Image
  zimage.py           load_pipeline / render for Z-Image, shared by the CLI above and the trainer
  twitter.py          create_tweet(text, media_path)
  generate.py         CLI: the full pipeline (--dry-run skips the tweet)
  describe.py         CLI: sample descriptions from a model
  review.py           CLI: generate reviews for an album, given its cover caption
  scrape/
    releases.py         fetch random releases into the DB
    reviewed_albums.py  look up a review source's albums on Discogs and add them (--source pitchfork|mard)
    images.py           download every release's cover into the raw image dir
  build/
    text_datasets.py    DB + review source -> description and review JSONL (--reviews pitchfork|mard)
    review_samples.py   review dataset -> caption/review training set (min review length, cap per album)
    pad_images.py       raw covers -> 512px white-padded squares
    clean_images.py     delete images PIL cannot read
    image_captions.py   write metadata.csv (file_name,text) for LoRA training
    cover_manifest.py   index the raw covers usable for Z-Image training (size, shape, caption) as JSONL
    token_lengths.py    token length stats of the datasets, for choosing --max-length
    dataset_stats.py    distribution of genres, decades, formats, artists and re-pressings (--manifest for the cover set)
  train/
    text.py             fine-tune GPT-2 (full) or Mistral/Qwen (LoRA) on descriptions or reviews
    artwork_zimage.py   train a cover LoRA on Z-Image from the raw covers, streaming (for a rented 24 GB+ GPU)
scripts/
  generate.sh         run the pipeline and tee to logs/generation_<timestamp>.txt (what a cron job should call)
  train_lora.sh       train the artwork LoRA with the diffusers example script
docs/blogpost.txt     narrative write-up of the approach and what was learned
```

## Text formats

Defined in `release_format.py`. Album description, one JSONL record per album in `albumDescriptionDataset.jsonl`:

```
{"text": "### Artist: Gary Numan\nTitle: Telekon\nGenre: Electronic, Synth-pop, New Wave\nYear: 1980\n\tA1: This Wreckage\n\tA2: ...\n"}
```

Review record in `albumReviewDataset*.jsonl`: `{"input": "Artist: ...\nTitle: ...\nGenre: ...\nYear: ...", "output": "<review text>"}`. `build/review_samples.py` turns such files (default: the Bandcamp one; `--input` takes several) into `reviewTrainingDataset.jsonl` records `{"caption", "review"}`, where the caption is `cover_caption(...)`. It keeps reviews of 15 to 80 words (`--min-words`, `--max-words`), in English (`--language`), that use at least one word about the sound from its `MUSIC_WORDS` list (`--min-music-words`), at most 5 per album (`--max-per-album`): 55,780 Bandcamp reviews from 26,365 albums. `reviewTrainingDataset_unfiltered.jsonl` is the earlier set without the upper length, language and sound-word filters (117,736 reviews); `reviewTrainingDataset_amazon.jsonl` is the same sampling of the Amazon/Discogs set (11,240 reviews). Review training text is `{caption}\nReview: {review}{eos}` (`release_format.review_prompt`); the loss covers only the review and its end-of-text token, not the caption.

Image prompt for the SD 1.5 LoRA (training captions and inference): `{genre} album by {artist} titled '{title}' from {year}, tracks include {first 3 tracks}`.

Cover caption for Z-Image (`cover_caption`): `Album cover of "{title}" by "{artist}". {genre}, {year}.` Z-Image renders text, so the two names printed on a cover are quoted and track names are left out. Generation with a Z-Image LoRA must use this format.

## Artwork models

The bot renders with Stable Diffusion 1.5 plus the LoRA in `album-cover-lora/` (`artwork.py`), trained by `scripts/train_lora.sh` on the pre-padded 512px set in `IMAGE_DIR`. Those white pad bars are why generated covers need the trim step.

`train/artwork_zimage.py` is the successor in preparation: a LoRA on `Tongyi-MAI/Z-Image` (6B, Apache 2.0). It needs no preprocessed image set:

- `build/cover_manifest.py` (about 40 s) writes `coverManifest.jsonl`, keeping covers with short side >= 480 px and nearly square, one per album (112k of 176k). Discogs serves at most 600 px, so training is at 512 px.
- The trainer reads the raw covers, centre-crops and resizes them in DataLoader workers (about 280 covers/s with 8 workers on the server, far more than a GPU consumes), and runs the VAE and text encoder on the GPU per batch. Nothing is cached, so resolution or cropping can change without reprocessing.
- It imports neither the database nor `.env`, so a rented machine needs only the repo, `uv sync`, the raw cover directory and the manifest: `--image-dir`, `--manifest`.
- Start with `--max-train-steps 20`; it prints measured covers/s, peak GPU memory and the projected time per epoch. `--quantize --gradient-checkpointing --batch-size 1` is for small GPUs.
- Measured speeds at 512px: RTX 5090 (32 GB) unquantized, batch 1, no gradient checkpointing: 4.2 covers/s, 27.6 GB peak, and batch 2 runs out of memory. With gradient checkpointing batch 4/8/16 give 2.8/2.5/2.3 covers/s, so larger batches buy nothing; use batch 1 with `--gradient-accumulation-steps 4`. RTX 3060 quantized: 0.36 covers/s.
- Cover captions use the real genre for releases without styles (`none_without_styles=False`), unlike the description datasets. A caption over 300 characters (`COVER_CAPTION_MAX_CHARS`) loses trailing styles until it fits; this affects about 60 of 112k covers and keeps peak training memory near 27.4 GB on a 32 GB card, where a 541-character caption reached 28.1 GB and, with allocator fragmentation, ran out of memory. Launch training with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. 10% of training steps drop the caption (`--caption-dropout`). Each checkpoint renders three sample covers of imaginary albums into `samples/`.

### Training on a rented GPU (Vast.ai)

The `vastai` CLI (`uvx vastai`) is configured on the desktop, not the server. The account is shared between sessions: record the instance id you create and never touch another.

1. Pick an RTX 5090 offer with `cuda_max_good>=13.2` (the lockfile's torch needs it) and real bandwidth; test it after boot before using it (one host advertised 710 Mbps and delivered 3 MB/s down, 0.2 MB/s up). Image `pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel`, 80 GB disk.
2. On the instance: install uv, clone the repo into `/workspace`, `uv sync`, download `Tongyi-MAI/Z-Image`.
3. From the desktop, detached: `scripts/push_covers.sh root@HOST PORT` copies the manifest and the covers in random order (about 2.5 MB/s, a few hours) and marks `/workspace/UPLOAD_DONE`.
4. On the instance: `scripts/train_zimage_while_uploading.sh TOTAL_STEPS [trainer options]` trains in 1000-step rounds on whatever has arrived, re-reading the manifest each round, with output in `/workspace/album-cover-zimage-lora`.
5. Copy checkpoints home regularly; a stopped instance may not be restartable.
- The training step follows diffusers' `examples/dreambooth/train_dreambooth_lora_z_image.py` (see its `README_z_image.md`); that script itself preloads the whole dataset into memory and cannot take this many images.
- Generating with a Z-Image LoRA is not wired into `artwork.py` yet.

## Duplicates and skew

Releases were scraped at random, so the data mirrors Discogs: Rock about a third, Electronic nearly as much, Children's under 1%; "Various" compilations are 6% (`build/dataset_stats.py` shows all of it). Genre is deliberately left unbalanced.

Discogs lists every pressing of an album as a separate release. `release_format.album_keys` identifies pressings of one album (same Discogs master, or same artist and title), and both `build/text_datasets.py` and `build/cover_manifest.py` keep only the first one.

## Description models and prompts

`config.DESCRIPTION_MODEL` is the model the pipeline uses and `config.DESCRIPTION_PROMPT` the text after EOS that starts a description. They go together:

- `finetuned/` (GPT-2, 2023, the default): trained without the `### ` prefix, prompt `'\nArtist:'`.
- Models trained on the current `### `-prefixed dataset (`gpt2-descriptions-finetuned*`, Mistral and Qwen adapters): prompt `''`.

`load_model` treats a directory containing `adapter_config.json` as a LoRA adapter and loads its base model 4-bit quantized from Hugging Face; anything else is loaded as a full model. `generate.py` and `describe.py` take the model and prompt as options.

## Data and models on disk (git-ignored)

- `DiscogsDataset.db` - about 431,600 releases. `releases.txt` - 2023 plain-text dataset.
- `albumDescriptionDataset.jsonl` (320k), `albumReviewDataset_bandcamp.jsonl` (379k Bandcamp fan reviews, built by the separate `bandcamp_reviews` project), `albumReviewDataset_amazon.jsonl` (102k), `albumTextToImageDataset.csv` (unused by current code).
- Review sources: `reviews.csv` (Pitchfork), `music_album_reviews.csv`, `mard/`.
- Review sites that cannot be scraped (checked 2026-12-12 with a plain client): Rate Your Music (`robots.txt` disallows everything for unnamed clients and its terms forbid automated access), Sputnikmusic (`robots.txt` carries `Content-Signal: ai-train=no`), Album of the Year (Cloudflare challenge on every page; AI crawlers disallowed by name), Bandcamp (bot challenge on pages and API).
- Description models: `finetuned/`, `gpt2-descriptions-finetuned/`, `gpt2-descriptions-finetuned-old/`, `checkpoint-52500/` (GPT-2), `mistral-descriptions-finetune-old/` (Mistral-7B LoRA), `qwen2.5_1.5b_descriptions_finetuned/`, `qwen3_1.7b_descriptions_finetuned/`, `llama2-7b-finetune-brev/`.
- Description model `qwen3_4b_descriptions_finetuned/`: Qwen3 4B LoRA trained on `albumDescriptionDataset.jsonl` (real genres; albums over 256 tokens left out with `--drop-long`), stopped on a plateau after one pass, validation loss 1.716. Use it with `--description-model qwen3_4b_descriptions_finetuned --description-prompt '### Artist:'`. With that prompt 24 of 24 samples ended by themselves and 23 parsed; with an empty prompt about one sample in six starts with stray text instead of `###` and never becomes an album. It invents artists but also reuses real names, so the Discogs popularity check still matters. Trained on a rented RTX 5090 with `--model qwen3-4b --task descriptions --max-length 256 --drop-long --full-precision --batch-size 8 --gradient-accumulation-steps 2 --save-steps 1000`: 2.7 steps of 16 albums per second, one pass in about 2 hours.
- `albumDescriptionDataset.jsonl` (315,942 albums) writes a release's real genres; `albumDescriptionDataset_legacy.jsonl` (320,176) is the earlier build with `Genre: None` for releases without styles, which the GPT-2 and older adapters were trained on (`build/text_datasets.py --legacy-none-genre` reproduces it).
- Review model `qwen3_4b_reviews_woob_finetuned/`: Qwen3 4B LoRA trained on `reviewTrainingDataset_woob_sampled.jsonl`, stopped on a plateau after 2.5 passes, best validation loss 3.339 at step 1,800. Its reviews are opinionated and mixed (praise, criticism, comparisons with earlier albums), unlike the uniformly positive Bandcamp model. `reviewTrainingDataset_woob.jsonl` (22,241 input/output reviews of 3,082 well-known albums, collected by the owner) is its source; the sampled file was built with `build/review_samples.py --input reviewTrainingDataset_woob.jsonl --output reviewTrainingDataset_woob_sampled.jsonl --min-words 5 --max-words 120 --min-music-words 0 --max-per-album 20` (16,114 reviews, 3,003 albums).
- Review models: `qwen3_4b_reviews_finetuned/` (Qwen3 4B LoRA trained on `reviewTrainingDataset.jsonl`; stopped on a plateau after 2.2 passes, best validation loss 3.275 at step 6,500) and `qwen3_1.7b_reviews_finetuned/` (a 1,000-step trial on the unfiltered set). Generate with `uv run python -m albumgen.review --model-path qwen3_4b_reviews_finetuned --caption '<cover caption>'`. Train with `uv run python -m albumgen.train.text --model qwen3-4b --task reviews --max-length 256 --wandb`; on a rented 32 GB GPU add `--full-precision --batch-size 8 --gradient-accumulation-steps 2` (16 per step runs out of memory), which trains at about 44 reviews per second on an RTX 5090, a pass over the set in 20 minutes.
- Text training (`train/text.py`) holds out `--eval-examples` (1000; for reviews whole albums) and computes the validation loss at every checkpoint (`--save-steps`). It stops when that loss has not dropped by `--min-improvement` (0.002) for `--patience` (3) checkpoints in a row, and saves the checkpoint with the best validation loss as the final model. Batches are grouped by length. `--wandb` logs to project `AIAlbumGenerator` (override with `WANDB_PROJECT`) as run `<model>-<task>`; the server is logged in through `~/.netrc`. On the 3060, Qwen3 1.7B trains reviews at about 1.9 s per optimizer step of 16 reviews (2.2 s before length grouping); a pass over the training set is about 4 hours. `qwen3_1.7b_reviews_finetuned/` holds a 1,000-step trial (14% of one pass, trained without validation): it writes short fan-style reviews that end by themselves.
- Artwork LoRA: `album-cover-lora/checkpoint-5400`, `checkpoint-15000/`. The LoRA itself is `pytorch_lora_weights.safetensors`; the rest of each checkpoint is resume state.
- Each run keeps its final model (where one was saved) and its last checkpoint only.
- `coverManifest.jsonl` - index of the 112k raw covers used for Z-Image training.
- `generated_images/`, `logs/`, `wandb/` - outputs of past runs.
- `archive/` - leftovers from older copies of the project (pre-2025 git history as a bundle, CLIP-like experiment weights, old patches). Not used by any code.

## Pitfalls

- `build/text_datasets.py` and `build/image_captions.py` overwrite the dataset files that existing models were trained on. Use their output options to write elsewhere when experimenting.
- Description models trained before the `CausalLMCollator` in `train/text.py` (`gpt2-descriptions-finetuned*`, the Qwen and Mistral description adapters) never emit end-of-text: their dataset texts had no EOS and the old collator ignored the EOS label, so they generate until `max_new_tokens`. Training now appends the tokenizer's EOS and trains on it.
- `genre_str` gives `None` for a release without styles even if it has genres. The datasets and models were built that way, so it is kept.
- GPT-2 description models reproduce real artists and "Various" compilations; the Discogs popularity check (`--max-artist-popularity`, default 1000) and a sampling temperature of 1.3 are the mitigations.
- One GPU job at a time: the card has 12 GB, and a training run alongside the pipeline makes Stable Diffusion run out of memory.
- `generate.trim_image` trims with a 45% fuzz. On a low-contrast cover that matches the whole image, so such covers are kept untrimmed (ImageMagick 7 errors on them; older versions cut them to 1x1).
- Description models trained on the `### ` dataset do not learn to stop and ramble on with empty track lines until the token limit; `parse_description` drops tracks without a title.
- The server cannot load models much beyond what fits 12 GB VRAM / 15 GB RAM. Larger fine-tunes need a rented GPU.
- Nothing schedules the bot at present.
- The pre-2025 git history contained hardcoded API credentials. Never push `archive/local-copy/old-history-2023-2025.bundle` anywhere.
