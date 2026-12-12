"""Post to Twitter. Needs the TWITTER_* variables in .env."""
import os

import tweepy
from dotenv import load_dotenv

from albumgen import config

load_dotenv(config.ROOT / '.env')


def create_tweet(text, media_path):
    api_key = os.environ['TWITTER_API_KEY']
    api_secret = os.environ['TWITTER_API_SECRET']
    access_token = os.environ['TWITTER_ACCESS_TOKEN']
    access_token_secret = os.environ['TWITTER_ACCESS_TOKEN_SECRET']

    # Media upload is only available through the v1.1 API, posting through v2
    auth = tweepy.OAuthHandler(api_key, api_secret)
    auth.set_access_token(access_token, access_token_secret)
    api = tweepy.API(auth)
    client = tweepy.Client(os.environ['TWITTER_BEARER_TOKEN'], api_key, api_secret,
                           access_token, access_token_secret)

    media = api.media_upload(filename=str(media_path))
    client.create_tweet(text=text, media_ids=[media.media_id_string])
