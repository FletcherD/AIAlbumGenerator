"""Rate-limited access to the Discogs API. Needs DISCOGS_TOKEN in .env."""
import os
import re
import time
import urllib.parse

import requests
from dotenv import load_dotenv

from albumgen import config

load_dotenv(config.ROOT / '.env')

API_URL = 'https://api.discogs.com/'
_TOKEN_PARAM = 'token=' + os.environ['DISCOGS_TOKEN']
RELEASE_URL = API_URL + 'releases/{}?' + _TOKEN_PARAM
ARTIST_SEARCH_URL = API_URL + 'database/search?artist={}&type=release&per_page=100&' + _TOKEN_PARAM
RELEASE_SEARCH_URL = API_URL + 'database/search?artist={}&release_title={}&type=release&per_page=50&' + _TOKEN_PARAM

_requests_remaining = 60


def api_get(url):
    global _requests_remaining
    if _requests_remaining <= 5:
        print(f'  Rate limit low ({_requests_remaining} remaining), waiting 10s...')
        time.sleep(10)

    while True:
        response = requests.get(url)
        if 'x-discogs-ratelimit-remaining' in response.headers:
            _requests_remaining = int(response.headers['x-discogs-ratelimit-remaining'])
        data = response.json()
        message = data.get('message', '').lower() if isinstance(data, dict) else ''
        if 'rate limit' in message:
            print('Hit rate limit, waiting 60 seconds...')
            time.sleep(60)
        elif 'quickly' in message:
            print('Requests too quick, waiting 10 seconds...')
            time.sleep(10)
        else:
            return data


def get_release(release_id):
    """Full release JSON. A release that does not exist comes back as {'message': ...}."""
    return api_get(RELEASE_URL.format(release_id))


def search_releases(artist, title):
    """Search results for an artist and release title, or None if there are none."""
    data = api_get(RELEASE_SEARCH_URL.format(urllib.parse.quote(artist), urllib.parse.quote(title)))
    return data.get('results') or None


def _search_result_artist(result):
    artist = result['title'].split(' - ')[0]
    return re.sub(r' \([0-9]*\)', '', artist)


def get_artist_popularity(artist):
    """Total number of Discogs users who own a release by this artist. 0 if the artist is unknown."""
    data = api_get(ARTIST_SEARCH_URL.format(urllib.parse.quote(artist)))
    return sum(result['community']['have'] for result in data['results']
               if _search_result_artist(result).lower().startswith(artist.lower()))
