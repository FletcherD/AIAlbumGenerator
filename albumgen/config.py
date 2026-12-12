"""Every path and model location the project uses. Nothing else hardcodes a path."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Scraped Discogs data
DB_PATH = ROOT / 'DiscogsDataset.db'
RAW_IMAGE_DIR = Path('/media/media/Storage/Media/DiscogsImageDatasetRaw')
IMAGE_DIR = Path('/media/media/Storage/Media/DiscogsImageDataset')
IMAGE_CAPTIONS_CSV = IMAGE_DIR / 'metadata.csv'
# Index of the raw covers usable for Z-Image training (albumgen.build.cover_manifest)
COVER_MANIFEST = ROOT / 'coverManifest.jsonl'

# Review sources
PITCHFORK_REVIEWS_CSV = ROOT / 'reviews.csv'
MARD_METADATA = ROOT / 'mard' / 'mard_metadata.json'
MARD_REVIEWS = ROOT / 'mard' / 'mard_reviews.json'

# Training datasets
DESCRIPTION_DATASET = ROOT / 'albumDescriptionDataset.jsonl'
REVIEW_DATASET = ROOT / 'albumReviewDataset.jsonl'
BANDCAMP_REVIEWS = ROOT / 'albumReviewDataset_bandcamp.jsonl'
REVIEW_TRAINING_DATASET = ROOT / 'reviewTrainingDataset.jsonl'

# Models
DESCRIPTION_MODEL = ROOT / 'finetuned'
# Text after the EOS token that starts a description. The 2023 GPT-2 model in finetuned/ needs
# '\nArtist:'. Models trained on the "### "-prefixed datasets need ''.
DESCRIPTION_PROMPT = '\nArtist:'
ARTWORK_LORA_DIR = ROOT / 'album-cover-lora'
STABLE_DIFFUSION_BASE = 'runwayml/stable-diffusion-v1-5'
ZIMAGE_BASE = 'Tongyi-MAI/Z-Image'
ZIMAGE_LORA_DIR = ROOT / 'album-cover-zimage-lora'

# Outputs
GENERATED_IMAGE_DIR = ROOT / 'generated_images'
