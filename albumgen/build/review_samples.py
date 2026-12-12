"""Sample a review training set from a review dataset: cover caption -> review.

Reads records {"input": "Artist: ...\\nTitle: ...\\nGenre: ...\\nYear: ...", "output": review} and writes
{"caption", "review"} with the caption the cover model uses. Short reviews are dropped and each album
contributes a limited number of reviews, so heavily reviewed albums do not dominate.
"""
import argparse
import collections
import json
import random

from tqdm import tqdm

from albumgen import config
from albumgen.release_format import cover_caption

FIELDS = ('Artist', 'Title', 'Genre', 'Year')


def album_caption(album_text):
    """Cover caption for an album header, or None if it lacks one of the four fields."""
    fields = dict(line.split(': ', 1) for line in album_text.split('\n') if ': ' in line and not line.startswith('\t'))
    if not all(fields.get(name) for name in FIELDS):
        return None
    return cover_caption(fields['Artist'], fields['Title'], fields['Genre'], fields['Year'])


def main():
    parser = argparse.ArgumentParser(description='Sample a caption -> review training set',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--input', default=config.BANDCAMP_REVIEWS, help='Review dataset JSONL with input/output records')
    parser.add_argument('--output', default=config.REVIEW_TRAINING_DATASET, help='Training set JSONL to write')
    parser.add_argument('--min-words', type=int, default=15, help='Drop reviews shorter than this')
    parser.add_argument('--max-per-album', type=int, default=5, help='Most reviews taken from one album')
    parser.add_argument('--seed', type=int, default=0, help='Seed for choosing reviews and for the output order')
    args = parser.parse_args()

    reviews_by_album = collections.defaultdict(list)
    total = too_short = 0
    with open(args.input, encoding='utf-8') as f:
        for line in tqdm(f, desc='Reading reviews', unit=' reviews'):
            record = json.loads(line)
            total += 1
            review = ' '.join(record['output'].split())
            if len(review.split()) < args.min_words:
                too_short += 1
                continue
            reviews_by_album[record['input']].append(review)

    rng = random.Random(args.seed)
    samples = []
    no_caption = over_cap = 0
    for album_text, reviews in reviews_by_album.items():
        caption = album_caption(album_text)
        if caption is None:
            no_caption += len(reviews)
            continue
        if len(reviews) > args.max_per_album:
            over_cap += len(reviews) - args.max_per_album
            reviews = rng.sample(reviews, args.max_per_album)
        samples.extend({'caption': caption, 'review': review} for review in reviews)
    rng.shuffle(samples)

    with open(args.output, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f'{total:8d} reviews read')
    print(f'{too_short:8d} under {args.min_words} words')
    print(f'{no_caption:8d} of an album without artist, title, genre or year')
    print(f'{over_cap:8d} beyond {args.max_per_album} per album')
    print(f'{len(samples):8d} kept, from {len({s["caption"] for s in samples})} albums')
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
