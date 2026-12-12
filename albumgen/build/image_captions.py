"""Write the caption file (file_name,text) for the LoRA training images."""
import argparse
import csv
import random

from tqdm import tqdm

from albumgen import config, discogs_db
from albumgen.release_format import release_image_prompt


def main():
    parser = argparse.ArgumentParser(description='Write captions for the processed cover images',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--output', default=config.IMAGE_CAPTIONS_CSV, help='Caption CSV to write')
    args = parser.parse_args()

    release_ids = discogs_db.all_release_ids()
    random.seed('dongs')
    random.shuffle(release_ids)

    written = 0
    with open(args.output, mode='w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file, quoting=csv.QUOTE_ALL, escapechar='\\', doublequote=True)
        writer.writerow(['file_name', 'text'])

        for release_id in tqdm(release_ids, desc='Writing captions'):
            image_path = config.IMAGE_DIR / f'{release_id}.jpg'
            if not image_path.exists():
                continue
            release = discogs_db.get_release(release_id)
            if 'genres' not in release or release['year'] == 0:
                continue
            try:
                writer.writerow([str(image_path), release_image_prompt(release)])
                written += 1
            except Exception as e:
                tqdm.write(f'Skipping release {release_id}: {type(e).__name__}: {e}')

    print(f'Wrote {written} captions to {args.output}')


if __name__ == '__main__':
    main()
