"""Build the description and review training datasets from the Discogs database.

Every unique English-language album becomes a line of the description dataset. Albums that
also appear in the chosen review source become one line per review in the review dataset.
"""
import argparse
import functools
import itertools
import json
import os
from multiprocessing import Pool

import langdetect
import pandas as pd
from langdetect.lang_detect_exception import LangDetectException
from tqdm import tqdm

from albumgen import config, discogs_db, mard
from albumgen.release_format import (
    DESCRIPTION_PREFIX,
    album_keys,
    artist_str,
    description_str,
    normalize_for_matching,
)

# langdetect samples randomly unless seeded; seeding makes dataset builds reproducible
langdetect.DetectorFactory.seed = 0


def album_key(artist, title):
    return normalize_for_matching(artist), normalize_for_matching(title)


def pitchfork_reviews():
    """Review records keyed by album. Uses the short blurb where there is one, else the full review."""
    reviews = {}
    for _, row in pd.read_csv(config.PITCHFORK_REVIEWS_CSV).iterrows():
        text = row['small_text'] if isinstance(row['small_text'], str) else row['review']
        if isinstance(text, str):
            reviews[album_key(str(row['artist']), str(row['album']))] = [{'output': text.strip()}]
    return reviews


def mard_reviews():
    """Review records keyed by album. An album has one record per Amazon review."""
    reviews_by_id = mard.load_reviews()
    reviews = {}
    for amazon_id, album in mard.load_metadata().items():
        key = album_key(album['artist'], album['title'])
        if key in reviews or amazon_id not in reviews_by_id:
            continue
        records = [{'output': review['reviewText'].strip(),
                    'metadata': {'amazon_id': amazon_id,
                                 'reviewer': review.get('reviewerName', 'Unknown'),
                                 'rating': review.get('overall'),
                                 'summary': review.get('summary', '')}}
                   for review in reviews_by_id[amazon_id] if review.get('reviewText')]
        if records:
            reviews[key] = records
    return reviews


REVIEW_SOURCES = {'pitchfork': pitchfork_reviews, 'mard': mard_reviews}


def describe_release(id_and_release, none_without_styles=False):
    """Worker: (id, release) -> (id, artist, title, description, is_english, album keys), or (id, error string).

    Language detection is what takes the time, so it runs here in the worker processes.
    """
    release_id, release = id_and_release
    try:
        description = description_str(release, none_without_styles)
        try:
            is_english = langdetect.detect(description) == 'en'
        except LangDetectException:
            is_english = False
        return release_id, str(artist_str(release)), str(release['title']), description, is_english, album_keys(release)
    except Exception as e:
        # Scraped release JSON is irregular; a release that lacks an expected field is skipped
        return release_id, f'{type(e).__name__}: {e}'


def build(reviews, description_output, review_output, limit=None, processes=None, none_without_styles=False):
    seen_albums = set()
    stats = {'albums': 0, 'duplicates': 0, 'not English': 0, 'malformed': 0, 'albums with reviews': 0, 'reviews': 0}
    total = discogs_db.count_releases() if limit is None else limit
    releases = itertools.islice(discogs_db.iter_releases(), limit)

    with open(description_output, 'w') as description_file, open(review_output, 'w') as review_file, \
            Pool(processes) as pool:
        for release_id, *result in tqdm(pool.imap(functools.partial(describe_release, none_without_styles=none_without_styles), releases, chunksize=256), total=total,
                                        desc='Processing releases'):
            if len(result) == 1:
                tqdm.write(f'Skipping release {release_id}: {result[0]}')
                stats['malformed'] += 1
                continue
            artist, title, description, is_english, keys = result

            if any(key in seen_albums for key in keys):
                stats['duplicates'] += 1
                continue
            seen_albums.update(keys)
            if not is_english:
                stats['not English'] += 1
                continue

            description_file.write(json.dumps({'text': DESCRIPTION_PREFIX + description}) + '\n')
            stats['albums'] += 1

            album_reviews = reviews.get(album_key(artist, title), [])
            for review in album_reviews:
                review_file.write(json.dumps({'input': description.strip(), **review}) + '\n')
            stats['reviews'] += len(album_reviews)
            stats['albums with reviews'] += bool(album_reviews)

    for name, value in stats.items():
        print(f'{value:>8} {name}')
    print(f'Wrote {description_output} and {review_output}')


def main():
    parser = argparse.ArgumentParser(description='Build the description and review training datasets',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--reviews', required=True, choices=sorted(REVIEW_SOURCES), help='Review source to match albums against')
    parser.add_argument('--description-output', default=config.DESCRIPTION_DATASET, help='Description dataset to write')
    parser.add_argument('--review-output', default=config.REVIEW_DATASET, help='Review dataset to write')
    parser.add_argument('--limit', type=int, help='Only read this many releases (for a quick trial run)')
    parser.add_argument('--legacy-none-genre', action='store_true',
                        help='Write "Genre: None" for a release without styles even if it has genres, as the datasets of the 2023-2025 models did')
    parser.add_argument('--processes', type=int, default=os.cpu_count(), help='Number of worker processes')
    args = parser.parse_args()

    reviews = REVIEW_SOURCES[args.reviews]()
    print(f'{len(reviews)} reviewed albums in {args.reviews}')
    build(reviews, args.description_output, args.review_output, args.limit, args.processes, args.legacy_none_genre)


if __name__ == '__main__':
    main()
