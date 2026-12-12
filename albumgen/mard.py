"""Loader for the MARD dataset of Amazon album reviews (see mard/README.txt)."""
import json

from tqdm import tqdm

from albumgen import config


def _read_json_lines(path, desc):
    with open(path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc=desc):
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def load_metadata():
    """Album metadata keyed by amazon-id, for albums that have an artist and a title."""
    return {album['amazon-id']: album
            for album in _read_json_lines(config.MARD_METADATA, 'Loading MARD metadata')
            if 'amazon-id' in album and 'artist' in album and 'title' in album}


def load_reviews():
    """Lists of review records keyed by amazon-id."""
    reviews = {}
    for review in _read_json_lines(config.MARD_REVIEWS, 'Loading MARD reviews'):
        if 'amazon-id' in review:
            reviews.setdefault(review['amazon-id'], []).append(review)
    return reviews
