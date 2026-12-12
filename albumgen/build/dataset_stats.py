"""Show how the scraped releases are distributed: genres, decades, formats, artists, re-pressings.

Run it on the whole database, or with --manifest on just the covers used for artwork training.
"""
import argparse
import json
import os
from collections import Counter
from multiprocessing import Pool

from tqdm import tqdm

from albumgen import discogs_db
from albumgen.release_format import artist_str, normalize_for_matching


def summarize(row):
    """Worker: (id, raw JSON) -> the few fields the statistics need."""
    release_id, json_data = row
    try:
        release = json.loads(json_data)
        year = release.get('year') or 0
        return {
            'id': release_id,
            'genres': release.get('genres', []),
            'styles': release.get('styles', []),
            'decade': f'{year // 10 * 10}s' if year else 'unknown',
            'country': release.get('country') or 'unknown',
            'format': (release.get('formats') or [{}])[0].get('name', 'unknown'),
            'artist': (artist_str(release) or 'unknown').strip(),
            'master': release.get('master_id') or None,
            'album': (normalize_for_matching(artist_str(release) or ''), normalize_for_matching(release.get('title', ''))),
        }
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return None


def print_counter(title, counter, total, top):
    print(f'\n{title}')
    for value, count in counter.most_common(top):
        print(f'  {count:>8} {count / total:6.1%}  {value}')
    if len(counter) > top:
        print(f'  ... {len(counter) - top} more')


def print_repeats(title, groups, total):
    """How much of the data sits in groups (albums, masters, artists) that occur more than once."""
    sizes = Counter(groups)
    repeated = sum(count for count in sizes.values() if count > 1)
    print(f'\n{title}: {len(sizes)} distinct among {total} releases; '
          f'{repeated / total:.1%} of releases share theirs with another release')
    for value, count in sizes.most_common(8):
        print(f'  {count:>8}  {value}')


def main():
    parser = argparse.ArgumentParser(description='Show how the scraped releases are distributed',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--manifest', help='Only count releases whose cover is in this manifest')
    parser.add_argument('--top', type=int, default=15, help='Rows to show per table')
    parser.add_argument('--processes', type=int, default=os.cpu_count(), help='Number of worker processes')
    args = parser.parse_args()

    only_ids = None
    if args.manifest:
        with open(args.manifest, encoding='utf-8') as f:
            only_ids = {int(json.loads(line)['file_name'].removesuffix('.jpg')) for line in f}

    rows = discogs_db.con.execute('SELECT id, jsonData FROM releases')
    with Pool(args.processes) as pool:
        releases = [release for release in tqdm(pool.imap(summarize, rows, chunksize=512),
                                                total=discogs_db.count_releases(), desc='Reading releases')
                    if release and (only_ids is None or release['id'] in only_ids)]
    total = len(releases)
    print(f'{total} releases')

    print_counter('Genre (a release can have several)', Counter(g for r in releases for g in r['genres']), total, args.top)
    print_counter('Style (a release can have several)', Counter(s for r in releases for s in r['styles']), total, args.top)
    print_counter('Decade', Counter(r['decade'] for r in releases), total, args.top)
    print_counter('Format', Counter(r['format'] for r in releases), total, args.top)
    print_counter('Country', Counter(r['country'] for r in releases), total, args.top)
    print_counter('Artist', Counter(r['artist'] for r in releases), total, args.top)
    print_repeats('Same artist and title', [r['album'] for r in releases], total)
    with_master = [r['master'] for r in releases if r['master']]
    print(f'\n{len(with_master) / total:.1%} of releases belong to a Discogs master (an album with several pressings)')
    print_repeats('Same Discogs master', with_master, len(with_master))


if __name__ == '__main__':
    main()
