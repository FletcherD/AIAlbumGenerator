"""Turn the raw scraped covers into 512px white-padded squares for LoRA training."""
import argparse
import os
from multiprocessing import Pool

from PIL import Image
from tqdm import tqdm

from albumgen import config

TARGET_SIZE = 512


def pad_to_square(filename):
    """Returns an error string if the image could not be processed, else None."""
    try:
        image = Image.open(config.RAW_IMAGE_DIR / filename)
        image.thumbnail((TARGET_SIZE, TARGET_SIZE), Image.Resampling.LANCZOS)
        canvas = Image.new('RGB', (TARGET_SIZE, TARGET_SIZE), 'white')
        canvas.paste(image, ((TARGET_SIZE - image.width) // 2, (TARGET_SIZE - image.height) // 2))
        canvas.save(config.IMAGE_DIR / filename, 'JPEG', quality=95)
    except Exception as e:
        return f'{filename}: {type(e).__name__}: {e}'


def main():
    parser = argparse.ArgumentParser(description='Pad raw covers to 512px squares',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--processes', type=int, default=os.cpu_count(), help='Number of worker processes')
    args = parser.parse_args()

    config.IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    done = set(os.listdir(config.IMAGE_DIR))
    todo = [name for name in os.listdir(config.RAW_IMAGE_DIR)
            if name.lower().endswith(('.jpg', '.jpeg', '.png')) and name not in done]
    print(f'{len(todo)} images to process, {len(done)} already done')

    failed = 0
    with Pool(args.processes) as pool:
        for error in tqdm(pool.imap_unordered(pad_to_square, todo, chunksize=64), total=len(todo),
                          desc='Padding images'):
            if error:
                tqdm.write(error)
                failed += 1
    print(f'Processed {len(todo) - failed} images, {failed} failed')


if __name__ == '__main__':
    main()
