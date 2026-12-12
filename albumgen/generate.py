"""The full pipeline: generate an imaginary album, render its artwork and tweet it."""
import argparse
import gc
import subprocess
import time

import langdetect
import torch
import transformers
from PIL import Image

from albumgen import artwork, config, discogs_api, twitter
from albumgen.release_format import image_prompt, parse_description
from albumgen.text_model import generate_description, load_model

TWEET_MAX_LENGTH = 280
MIN_COVER_SIZE = 256


def is_usable(album, description, max_artist_popularity):
    """Reject non-English albums and artists that are well known on Discogs."""
    language = langdetect.detect(description)
    print(f'Detected language: {language}')
    if language != 'en':
        return False

    popularity = discogs_api.get_artist_popularity(album['artist'])
    if popularity > 0:
        print(f'Artist exists on Discogs - Popularity: {popularity}')
    return popularity <= max_artist_popularity


def generate_album(model, tokenizer, prompt, temperature, max_artist_popularity):
    """Sample descriptions until one parses and passes the checks. Returns the parsed album."""
    while True:
        description = generate_description(model, tokenizer, prompt, temperature=temperature)
        try:
            album = parse_description(description)
        except ValueError:
            continue
        if is_usable(album, description, max_artist_popularity):
            print('--- Valid release, using ---')
            return album


def tweet_text(album):
    lines = ['{artist} - {title}'.format(**album),
             'Genre: {genre}'.format(**album),
             'Year: {year}'.format(**album),
             '']
    lines += ['- ' + line for line in album['track_lines']]
    while len('\n'.join(lines)) > TWEET_MAX_LENGTH:
        lines.pop()
    return '\n'.join(lines)


def trim_image(image_path):
    """Crop away the uniform border the LoRA tends to draw around covers (ImageMagick).

    On a low-contrast cover the fuzzy trim matches the whole image and leaves nothing;
    such a cover is kept untrimmed.
    """
    trimmed_path = image_path.with_suffix('.trimmed.png')
    result = subprocess.run(['convert', str(image_path), '-level', '0%,98%,1.0', '-fuzz', '45%', '-trim', '+repage',
                             str(trimmed_path)], capture_output=True, text=True)
    if result.returncode == 0 and min(Image.open(trimmed_path).size) >= MIN_COVER_SIZE:
        trimmed_path.replace(image_path)
    else:
        print(f'Keeping the cover untrimmed: {result.stderr.strip() or "trim left almost nothing"}')
        trimmed_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description='Generate an imaginary album and post it to Twitter',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--description-model', default=config.DESCRIPTION_MODEL,
                        help='Fine-tuned description model: a full model or a LoRA adapter directory')
    parser.add_argument('--description-prompt', default=config.DESCRIPTION_PROMPT,
                        help='Text after EOS that starts a description; depends on the model, see albumgen/config.py')
    parser.add_argument('--temperature', type=float, default=1.3, help='Sampling temperature for the description')
    parser.add_argument('--max-artist-popularity', type=int, default=1000,
                        help='Reject artists whose releases are owned by more Discogs users than this')
    parser.add_argument('--dry-run', action='store_true', help='Do everything except post the tweet')
    args = parser.parse_args()

    timestamp = int(time.time())
    transformers.set_seed(timestamp)

    model, tokenizer = load_model(args.description_model)
    album = generate_album(model, tokenizer, args.description_prompt, args.temperature, args.max_artist_popularity)
    # Make room on the GPU for Stable Diffusion
    del model
    gc.collect()
    torch.cuda.empty_cache()

    prompt = image_prompt(album['artist'], album['title'], album['genre'], album['year'], album['tracklist'])
    print(prompt)
    image_path = config.GENERATED_IMAGE_DIR / f'{timestamp}.png'
    artwork.generate_artwork(prompt).save(image_path)
    trim_image(image_path)

    text = tweet_text(album)
    print(text)
    if args.dry_run:
        print(f'Dry run: not tweeting. Image saved to {image_path}')
    else:
        twitter.create_tweet(text, image_path)


if __name__ == '__main__':
    main()
