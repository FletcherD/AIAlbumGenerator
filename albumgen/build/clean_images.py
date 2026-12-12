"""Remove image files that PIL cannot read."""
import argparse
import os
from multiprocessing import Pool
from pathlib import Path

from PIL import Image
from tqdm import tqdm

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.bmp', '.tiff', '.tif', '.webp'}


def is_corrupted(path):
    try:
        with Image.open(path) as image:
            image.verify()
        return False
    except Exception:
        return True


def main():
    parser = argparse.ArgumentParser(description='Remove corrupted images that cannot be read by PIL',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('directory', type=Path, help='Directory to scan for images')
    parser.add_argument('-p', '--processes', type=int, default=os.cpu_count(), help='Number of worker processes')
    parser.add_argument('-d', '--dry-run', action='store_true', help='List the corrupted files without removing them')
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error(f'{args.directory} is not a directory')

    paths = [path for path in args.directory.rglob('*')
             if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
    print(f'Found {len(paths)} image files in {args.directory}')

    with Pool(args.processes) as pool:
        flags = list(tqdm(pool.imap(is_corrupted, paths, chunksize=64), total=len(paths), desc='Checking images'))
    corrupted = [path for path, bad in zip(paths, flags) if bad]

    for path in corrupted:
        print(path)
        if not args.dry_run:
            path.unlink()
    print(f"{'Would remove' if args.dry_run else 'Removed'} {len(corrupted)} corrupted images")


if __name__ == '__main__':
    main()
