"""Fetch random Discogs releases into the database."""
import argparse
import random

from tqdm import tqdm

from albumgen import discogs_api, discogs_db

MAX_RELEASE_ID = 32000000


def main():
    parser = argparse.ArgumentParser(description='Fetch random Discogs releases into the database',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--count', type=int, default=1000,
                        help='Number of random release IDs to try; IDs that no longer exist add nothing')
    args = parser.parse_args()

    added = 0
    for _ in tqdm(range(args.count), desc='Fetching releases'):
        release_id = random.randint(0, MAX_RELEASE_ID)
        while discogs_db.get_release(release_id) is not None:
            release_id = random.randint(0, MAX_RELEASE_ID)

        release = discogs_api.get_release(release_id)
        if 'title' in release:
            tqdm.write('{}: {} - {}'.format(release_id, release['artists_sort'], release['title']))
            discogs_db.add_release(release_id, release)
            added += 1
    print(f'Added {added} releases, database now holds {discogs_db.count_releases()}')


if __name__ == '__main__':
    main()
