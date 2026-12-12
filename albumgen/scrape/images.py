"""Download the cover image of every release in the database into the raw image directory."""
import random
import subprocess
import time

from tqdm import tqdm

from albumgen import config, discogs_db


def image_url(release):
    if 'images' not in release:
        return None
    return release['images'][0]['resource_url'] or None


def download_image(release_id):
    """Download a release's cover if it has one and is not already on disk."""
    image_path = config.RAW_IMAGE_DIR / f'{release_id}.jpg'
    if image_path.exists():
        return
    url = image_url(discogs_db.get_release(release_id))
    if url is None:
        return

    result = subprocess.run(['yt-dlp', '-q', url, '-o', str(image_path)])
    if result.returncode != 0:
        tqdm.write(f'{release_id}: yt-dlp exited with {result.returncode}, pausing 30s')
        time.sleep(30)


def main():
    config.RAW_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    release_ids = discogs_db.all_release_ids()
    random.shuffle(release_ids)
    for release_id in tqdm(release_ids, desc='Downloading covers'):
        try:
            download_image(release_id)
        except Exception as e:
            tqdm.write(f'{release_id}: {e}')


if __name__ == '__main__':
    main()
