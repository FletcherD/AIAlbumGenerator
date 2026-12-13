"""Sample a review training set from review datasets: cover caption -> review.

Reads records {"input": "Artist: ...\\nTitle: ...\\nGenre: ...\\nYear: ...", "output": review} and writes
{"caption", "review"} with the caption the cover model uses. Kept are brief reviews in the wanted
language that talk about the music, and each album contributes a limited number of them, so heavily
reviewed albums do not dominate.
"""
import argparse
import collections
import json
import multiprocessing
import random
import re

import langdetect
from tqdm import tqdm

from albumgen import config
from albumgen.release_format import cover_caption

FIELDS = ('Artist', 'Title', 'Genre', 'Year')

# A review using one of these is talking about how the record sounds, not only that it is good
MUSIC_WORDS = frozenset("""
guitar guitars riff riffs riffing bass bassline basslines drum drums drumming drummer vocal vocals voice
voices singing singer synth synths synthesizer melody melodies melodic harmony harmonies rhythm rhythms
rhythmic groove grooves groovy beat beats production produced mix mixing mastering tone tones atmosphere
atmospheric texture textures lyrics lyrical chorus choruses hook hooks solo solos tempo percussion piano
keys keyboard keyboards sax saxophone horns trumpet strings violin cello sample samples sampling
distortion distorted reverb fuzz feedback drone drones ambient noise noisy acoustic instrumental
instrumentation arrangement arrangements composition compositions songwriting chords chord breakdown
breakdowns blast screams growls falsetto crooning banjo flute organ pads arpeggio arpeggios kick snare
hi-hats hihat sub bassy soundscape soundscapes sonic sonically crescendo dynamics lo-fi lofi psychedelic
dreamy heavy catchy haunting ethereal
""".split())
WORD = re.compile(r"[a-z][a-z'-]+")
LINK_OR_MARKUP = re.compile(r'https?://|www\.|\[/?(b|i|u|url|quote|img|spoiler)\b|<[a-z/]')


def music_word_count(review):
    return len({word for word in WORD.findall(review.lower()) if word in MUSIC_WORDS})


def album_caption(album_text):
    """Cover caption for an album header, or None if it lacks one of the four fields."""
    fields = dict(line.split(': ', 1) for line in album_text.split('\n') if ': ' in line and not line.startswith('\t'))
    if not all(fields.get(name) for name in FIELDS):
        return None
    return cover_caption(fields['Artist'], fields['Title'], fields['Genre'], fields['Year'])


def detect_language(review):
    langdetect.DetectorFactory.seed = 0
    try:
        return langdetect.detect(review)
    except langdetect.LangDetectException:
        return None


def main():
    parser = argparse.ArgumentParser(description='Sample a caption -> review training set',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--input', nargs='+', default=[config.BANDCAMP_REVIEWS],
                        help='Review dataset JSONL files with input/output records')
    parser.add_argument('--output', default=config.REVIEW_TRAINING_DATASET, help='Training set JSONL to write')
    parser.add_argument('--min-words', type=int, default=15, help='Drop reviews shorter than this')
    parser.add_argument('--max-words', type=int, default=80, help='Drop reviews longer than this; 0 for no limit')
    parser.add_argument('--min-music-words', type=int, default=1,
                        help='Drop reviews with fewer distinct words about the sound (instruments, production, ...)')
    parser.add_argument('--language', default='en', help='Keep only reviews in this language; empty for any')
    parser.add_argument('--max-per-album', type=int, default=5, help='Most reviews taken from one album')
    parser.add_argument('--seed', type=int, default=0, help='Seed for choosing reviews and for the output order')
    parser.add_argument('--processes', type=int, default=multiprocessing.cpu_count(), help='Language detection workers')
    args = parser.parse_args()

    dropped = collections.Counter()
    candidates = []
    total = 0
    for path in args.input:
        with open(path, encoding='utf-8') as f:
            for line in tqdm(f, desc=f'Reading {path}', unit=' reviews'):
                record = json.loads(line)
                total += 1
                review = ' '.join(record['output'].split())
                words = len(review.split())
                if words < args.min_words:
                    dropped[f'under {args.min_words} words'] += 1
                elif args.max_words and words > args.max_words:
                    dropped[f'over {args.max_words} words'] += 1
                elif LINK_OR_MARKUP.search(review):
                    dropped['with a link or markup'] += 1
                elif music_word_count(review) < args.min_music_words:
                    dropped[f'fewer than {args.min_music_words} words about the sound'] += 1
                else:
                    candidates.append((record['input'], review))

    if args.language:
        with multiprocessing.Pool(args.processes) as pool:
            languages = list(tqdm(pool.imap(detect_language, (review for _, review in candidates), chunksize=500),
                                  total=len(candidates), desc='Detecting language', unit=' reviews'))
        dropped[f'not in language "{args.language}"'] = sum(language != args.language for language in languages)
        candidates = [candidate for candidate, language in zip(candidates, languages) if language == args.language]

    reviews_by_album = collections.defaultdict(list)
    for album_text, review in candidates:
        if review in reviews_by_album[album_text]:
            dropped['repeated for the same album'] += 1
        else:
            reviews_by_album[album_text].append(review)

    rng = random.Random(args.seed)
    samples = []
    for album_text, reviews in reviews_by_album.items():
        caption = album_caption(album_text)
        if caption is None:
            dropped['of an album without artist, title, genre or year'] += len(reviews)
            continue
        if len(reviews) > args.max_per_album:
            dropped[f'beyond {args.max_per_album} per album'] += len(reviews) - args.max_per_album
            reviews = rng.sample(reviews, args.max_per_album)
        samples.extend({'caption': caption, 'review': review} for review in reviews)
    rng.shuffle(samples)

    with open(args.output, 'w', encoding='utf-8') as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False) + '\n')

    print(f'{total:8d} reviews read')
    for reason, count in dropped.items():
        print(f'{count:8d} {reason}')
    print(f'{len(samples):8d} kept, from {len({s["caption"] for s in samples})} albums')
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
