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
- Image dataset (outside the repo): `/media/media/Storage/Media/DiscogsImageDatasetRaw` (as scraped) and `/media/media/Storage/Media/DiscogsImageDataset` (512px padded squares + `metadata.csv`). These paths are hardcoded in `DiscogsDataset.py`, `postProcessDiscogsImages.py`, `trainLoRA.sh`; `generate.sh` hardcodes the repo path.

## Environment

`uv` project (`pyproject.toml`, `uv.lock`, Python 3.13). Run scripts with `uv run python <script>`. `requirements.txt` is an older pip list, not the source of truth.

Secrets are read from `.env` (git-ignored) via `python-dotenv`: `DISCOGS_TOKEN`, `TWITTER_API_KEY`, `TWITTER_API_SECRET`, `TWITTER_ACCESS_TOKEN`, `TWITTER_ACCESS_TOKEN_SECRET`, `TWITTER_BEARER_TOKEN`, `HF_TOKEN`, `OPENAI_API_KEY`.

## Text formats

Album description, one JSONL record per album in `albumDescriptionDataset.jsonl`:

```
{"text": "### Artist: Gary Numan\nTitle: Telekon\nGenre: Electronic, Synth-pop, New Wave\nYear: 1980\n\tA1: This Wreckage\n\tA2: ...\n"}
```

Review record in `albumReviewDataset*.jsonl`: `{"input": "Artist: ...\nTitle: ...\nGenre: ...\nYear: ...", "output": "<review text>"}`. `train.py` wraps these as `<|album|>...<|review|>...`.

Image prompt (used for LoRA training captions and at inference): `{genre} album by {artist} titled '{title}' from {year}, tracks include {first 3 tracks}`.

## Components

Scraping (Discogs API, rate-limited, needs `DISCOGS_TOKEN`):
- `discogsApi.py` - API wrapper with rate limiting: `getReleaseInfo`, `getArtistPopularity` (sum of "have" counts), `searchReleaseByArtistAndTitle`.
- `DiscogsDataset.py` - SQLite access to `DiscogsDataset.db`, table `releases(id, jsonData)` holding the raw release JSON. Also defines the image directory paths.
- `scrapeDiscogsData.py` - adds 1000 random releases per run.
- `scrapeDiscogsImages.py` - downloads cover images into the raw image dir.
- `findReviewedAlbumsInDiscogs.py`, `findMardAlbumsInDiscogs.py` - look up albums from the review sources on Discogs and add missing ones to the DB.

Dataset building:
- `createAlbumDescriptionDataset.py` - DB + `reviews.csv` (Pitchfork) -> `albumDescriptionDataset.jsonl`, `albumReviewDataset.jsonl`.
- `createAlbumDescriptionDatasetFromMard.py` - same outputs from the MARD Amazon review set (`mard/`, helpers in `mard_lookup.py`, `test_mard_script.py`). Writes the same output filenames as the script above.
- `createTextToImageDataset.py` - writes `metadata.csv` (`file_name,text`) into the image dataset dir.
- `postProcessDiscogsImages.py` - raw images -> 512px white-padded squares. `cleanImages.py <dir>` - removes unreadable images.
- `analyzeDatasetTokenLengths.py` - token length stats for choosing `--max-length`.

Training:
- `train.py --model <key> --task descriptions|reviews [--dataset f] [--epochs 3] [--max-length 512] [--save-steps 500] [--output-dir d] [--wandb] [--no-samples]`. Model keys: `gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl` (full fine-tune); `mistral-7b[-instruct]`, `qwen2.5-{1.5b,3b,7b}[-instruct]`, `qwen3-{1.7b,4b}` (LoRA via PEFT, 4-bit quantized for 4B and up). Default output dir is `./<model>_<task>_finetuned`; resumes from the latest checkpoint in it.
- `trainLoRA.sh` - SD 1.5 LoRA using `diffusers/examples/text_to_image/train_text_to_image_lora.py` (a local clone of huggingface/diffusers, git-ignored).

Inference and posting:
- `generate.py` - the full pipeline; `generate.sh` runs it and tees to `logs/generation_<timestamp>.txt`. Nothing schedules it at present.
- `inferAlbumDescription.py` - loads a quantized PEFT adapter (`modelPath` at top of file) and samples descriptions.
- `inferAlbumArtwork.py` - loads the LoRA from a checkpoint dir inside `album-cover-lora/`.
- `inferAlbumReview.py --model_path <dir> [--album_description s] [--interactive]` - GPT-2 review generation.
- `trimImage.sh` - ImageMagick trim of borders. `twitterApi.py` - `createTweet(text, mediaPath)`.
- `testLoRA.py` - one-off LoRA sample.

## Data and models on disk (git-ignored)

- `DiscogsDataset.db` - 431,603 releases. `releases.txt` - 2023 plain-text dataset.
- `albumDescriptionDataset.jsonl` (320k), `albumReviewDataset.jsonl` (379k), `albumReviewDataset_amazon.jsonl` (102k), `albumTextToImageDataset.csv`.
- Review sources: `reviews.csv` (Pitchfork), `music_album_reviews.csv`, `mard/`.
- Description models: `finetuned/` (GPT-2, 2023, the model `generate.py` points at), `gpt2-descriptions-finetuned/`, `gpt2-descriptions-finetuned-old/`, `checkpoint-52500/` (GPT-2), `mistral-descriptions-finetune-old/` (Mistral-7B LoRA), `qwen2.5_1.5b_descriptions_finetuned/`, `qwen3_1.7b_descriptions_finetuned/`, `llama2-7b-finetune-brev/`.
- Review models: `gpt2-review-finetuned/`, `gpt2-review-finetuned-pitchfork/`, `gpt2-review-finetuned-amazon/`, `qwen2.5_3b_reviews_finetuned/`, `qwen3_4b_reviews_finetuned/`.
- Artwork LoRA: `album-cover-lora/checkpoint-5400`, `checkpoint-15000/`. The LoRA itself is `pytorch_lora_weights.safetensors`; the rest of each checkpoint is resume state.
- Each run keeps its final model (where one was saved) and its last checkpoint only.
- `generated_images/`, `logs/`, `wandb/` - outputs of past runs.
- `archive/` - leftovers from older copies of the project (pre-2025 git history as a bundle, CLIP-like experiment weights, old patches). Not used by any code.

## Pitfalls

- `generate.py` and `inferAlbumDescription.py` are out of step: `generate.py` builds a `transformers` pipeline from `./finetuned/` and passes it to `inferAlbumDescription()`, which now expects a raw model with `.generate()`. Reconcile them before running the pipeline.
- `inferAlbumArtwork.getLatestCheckpoint()` takes `os.listdir(...)[-1]`, which is unordered; it is only reliable while `album-cover-lora/` holds a single checkpoint.
- `inferAlbumReview.py` defaults to `./gpt2-review-finetuned`, which has no top-level model, only `checkpoint-3000`. `testLoRA.py` points at a checkpoint that no longer exists.
- GPT-2 description models reproduce real artists and "Various" compilations; the Discogs popularity check in `generate.py` (reject above 1000) and a sampling temperature of 1.3 are the mitigations.
- The pre-2025 git history contained hardcoded API credentials. Never push `archive/local-copy/old-history-2023-2025.bundle` anywhere.

## References

- `blogpost.txt` - narrative write-up of the approach and what was learned.
- LoRA training script docs: `diffusers/examples/text_to_image/README.md`.
- MARD dataset description: `mard/README.txt`.
