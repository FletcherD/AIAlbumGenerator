"""Look up the albums of a review source on Discogs and add the missing ones to the database.

For each album the top Discogs search hit for its artist and title is fetched.
"""
import argparse

import pandas as pd
from tqdm import tqdm

from albumgen import config, discogs_api, discogs_db, mard


def pitchfork_albums():
    df = pd.read_csv(config.PITCHFORK_REVIEWS_CSV)
    return list(zip(df['artist'].astype(str), df['album'].astype(str)))


def mard_albums():
    return [(album['artist'], album['title']) for album in mard.load_metadata().values()]


SOURCES = {'pitchfork': pitchfork_albums, 'mard': mard_albums}


def unique_albums(albums):
    seen = set()
    unique = []
    for artist, title in albums:
        key = (artist.lower().strip(), title.lower().strip())
        if key not in seen:
            seen.add(key)
            unique.append((artist, title))
    return unique


def add_album(artist, title):
    """Add the top search hit for an album to the database. Returns True if a release was added."""
    results = discogs_api.search_releases(artist, title)
    if not results or 'id' not in results[0]:
        tqdm.write(f'  No results for {artist} - {title}')
        return False

    release_id = results[0]['id']
    if discogs_db.get_release(release_id) is not None:
        tqdm.write(f'  Release {release_id} already in database')
        return False

    release = discogs_api.get_release(release_id)
    if 'message' in release:
        tqdm.write(f"  Error fetching release {release_id}: {release['message']}")
        return False

    discogs_db.add_release(release_id, release)
    tqdm.write(f"  Added release {release_id}: {release.get('title', 'Unknown Title')}")
    return True


def main():
    parser = argparse.ArgumentParser(description='Add the albums of a review source to the Discogs database',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--source', required=True, choices=sorted(SOURCES), help='Review source to take albums from')
    parser.add_argument('--start', type=int, default=0, help='Album index to resume from after an interruption')
    args = parser.parse_args()

    albums = unique_albums(SOURCES[args.source]())
    print(f'{len(albums)} unique albums in {args.source}')

    added = 0
    progress = tqdm(albums[args.start:], desc='Looking up albums', unit='album')
    for artist, title in progress:
        try:
            added += add_album(artist, title)
        except Exception as e:
            tqdm.write(f'Error processing {artist} - {title}: {e}')
        progress.set_postfix(added=added)
    print(f'Added {added} new releases to the database')


if __name__ == '__main__':
    main()
