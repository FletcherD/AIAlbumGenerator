"""Index the raw covers that are usable for artwork training: one JSONL line per cover.

    {"file_name": "123.jpg", "width": 600, "height": 600, "text": "<image prompt>"}

This is the only preprocessing the Z-Image trainer needs. The images themselves stay as
scraped and are cropped and resized while training.
"""
import argparse
import json
import os
from multiprocessing import Pool

from PIL import Image
from tqdm import tqdm

from albumgen import config, discogs_db
from albumgen.release_format import album_keys, release_image_prompt


def image_size(filename):
    """(filename, width, height), or (filename, None, None) for a file PIL cannot read."""
    try:
        with Image.open(config.RAW_IMAGE_DIR / filename) as image:
            image.verify()
            return filename, *image.size
    except Exception:
        return filename, None, None


def main():
    parser = argparse.ArgumentParser(description='Index the raw covers usable for artwork training',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--output', default=config.COVER_MANIFEST, help='Manifest JSONL to write')
    parser.add_argument('--min-size', type=int, default=480, help='Smallest allowed short side in pixels')
    parser.add_argument('--min-aspect', type=float, default=0.9,
                        help='Smallest allowed short side / long side; covers are square, other scans are dropped')
    parser.add_argument('--processes', type=int, default=os.cpu_count(), help='Number of worker processes')
    args = parser.parse_args()

    filenames = sorted(name for name in os.listdir(config.RAW_IMAGE_DIR) if name.lower().endswith('.jpg'))
    stats = {'raw images': len(filenames), 'unreadable': 0, 'too small': 0, 'not square': 0,
             'no usable release data': 0, 'another pressing of a kept album': 0, 'kept': 0}
    seen_albums = set()

    with open(args.output, 'w', encoding='utf-8') as manifest, Pool(args.processes) as pool:
        for filename, width, height in tqdm(pool.imap(image_size, filenames, chunksize=256),
                                            total=len(filenames), desc='Indexing covers'):
            if width is None:
                stats['unreadable'] += 1
            elif min(width, height) < args.min_size:
                stats['too small'] += 1
            elif min(width, height) / max(width, height) < args.min_aspect:
                stats['not square'] += 1
            else:
                release = discogs_db.get_release(int(filename.removesuffix('.jpg')))
                try:
                    if 'genres' not in release or release['year'] == 0:
                        raise KeyError('genres or year')
                    text = release_image_prompt(release, none_without_styles=False)
                    keys = album_keys(release)
                except (KeyError, TypeError):
                    stats['no usable release data'] += 1
                    continue
                if any(key in seen_albums for key in keys):
                    stats['another pressing of a kept album'] += 1
                    continue
                seen_albums.update(keys)
                manifest.write(json.dumps({'file_name': filename, 'width': width, 'height': height, 'text': text},
                                          ensure_ascii=False) + '\n')
                stats['kept'] += 1

    for name, value in stats.items():
        print(f'{value:>8} {name}')
    print(f'Wrote {args.output}')


if __name__ == '__main__':
    main()
