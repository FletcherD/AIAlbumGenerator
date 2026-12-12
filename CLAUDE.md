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
  artwork.py          generate_artwork(prompt) with SD 1.5 + latest LoRA checkpoint; CLI renders one cover
  twitter.py          create_tweet(text, media_path)
  generate.py         CLI: the full pipeline (--dry-run skips the tweet)
  describe.py         CLI: sample descriptions from a model
  review.py           CLI: generate reviews for an album description
  scrape/
    releases.py         fetch random releases into the DB
    reviewed_albums.py  look up a review source's albums on Discogs and add them (--source pitchfork|mard)
    images.py           download every release's cover into the raw image dir
  build/
    text_datasets.py    DB + review source -> description and review JSONL (--reviews pitchfork|mard)
    pad_images.py       raw covers -> 512px white-padded squares
    clean_images.py     delete images PIL cannot read
    image_captions.py   write metadata.csv (file_name,text) for LoRA training
    token_lengths.py    token length stats of the datasets, for choosing --max-length
  train/
    text.py             fine-tune GPT-2 (full) or Mistral/Qwen (LoRA) on descriptions or reviews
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

Review record in `albumReviewDataset*.jsonl`: `{"input": "Artist: ...\nTitle: ...\nGenre: ...\nYear: ...", "output": "<review text>"}`; training wraps it as `<|album|>{input}<|review|>{output}<|endoftext|>`.

Image prompt (LoRA training captions and inference): `{genre} album by {artist} titled '{title}' from {year}, tracks include {first 3 tracks}`.

## Description models and prompts

`config.DESCRIPTION_MODEL` is the model the pipeline uses and `config.DESCRIPTION_PROMPT` the text after EOS that starts a description. They go together:

- `finetuned/` (GPT-2, 2023, the default): trained without the `### ` prefix, prompt `'\nArtist:'`.
- Models trained on the current `### `-prefixed dataset (`gpt2-descriptions-finetuned*`, Mistral and Qwen adapters): prompt `''`.

`load_model` treats a directory containing `adapter_config.json` as a LoRA adapter and loads its base model 4-bit quantized from Hugging Face; anything else is loaded as a full model. `generate.py` and `describe.py` take the model and prompt as options.

## Data and models on disk (git-ignored)

- `DiscogsDataset.db` - about 431,600 releases. `releases.txt` - 2023 plain-text dataset.
- `albumDescriptionDataset.jsonl` (320k), `albumReviewDataset.jsonl` (379k), `albumReviewDataset_amazon.jsonl` (102k), `albumTextToImageDataset.csv` (unused by current code).
- Review sources: `reviews.csv` (Pitchfork), `music_album_reviews.csv`, `mard/`.
- Description models: `finetuned/`, `gpt2-descriptions-finetuned/`, `gpt2-descriptions-finetuned-old/`, `checkpoint-52500/` (GPT-2), `mistral-descriptions-finetune-old/` (Mistral-7B LoRA), `qwen2.5_1.5b_descriptions_finetuned/`, `qwen3_1.7b_descriptions_finetuned/`, `llama2-7b-finetune-brev/`.
- Review models: `gpt2-review-finetuned/` (only `checkpoint-3000`), `gpt2-review-finetuned-pitchfork/`, `gpt2-review-finetuned-amazon/`, `qwen2.5_3b_reviews_finetuned/`, `qwen3_4b_reviews_finetuned/`.
- Artwork LoRA: `album-cover-lora/checkpoint-5400`, `checkpoint-15000/`. The LoRA itself is `pytorch_lora_weights.safetensors`; the rest of each checkpoint is resume state.
- Each run keeps its final model (where one was saved) and its last checkpoint only.
- `generated_images/`, `logs/`, `wandb/` - outputs of past runs.
- `archive/` - leftovers from older copies of the project (pre-2025 git history as a bundle, CLIP-like experiment weights, old patches). Not used by any code.

## Pitfalls

- `build/text_datasets.py` and `build/image_captions.py` overwrite the dataset files that existing models were trained on. Use their output options to write elsewhere when experimenting.
- `genre_str` gives `None` for a release without styles even if it has genres. The datasets and models were built that way, so it is kept.
- GPT-2 description models reproduce real artists and "Various" compilations; the Discogs popularity check (`--max-artist-popularity`, default 1000) and a sampling temperature of 1.3 are the mitigations.
- One GPU job at a time: the card has 12 GB, and a training run alongside the pipeline makes Stable Diffusion run out of memory.
- `generate.trim_image` trims with a 45% fuzz. On a low-contrast cover that matches the whole image, so such covers are kept untrimmed (ImageMagick 7 errors on them; older versions cut them to 1x1).
- Description models trained on the `### ` dataset do not learn to stop and ramble on with empty track lines until the token limit; `parse_description` drops tracks without a title.
- The server cannot load models much beyond what fits 12 GB VRAM / 15 GB RAM. Larger fine-tunes need a rented GPU.
- Nothing schedules the bot at present.
- The pre-2025 git history contained hardcoded API credentials. Never push `archive/local-copy/old-history-2023-2025.bundle` anywhere.
