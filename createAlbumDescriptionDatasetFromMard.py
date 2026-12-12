import math
import DiscogsDataset
import os
import csv
import re
import json
import random
import glob
import langdetect
import traceback
from tqdm import tqdm

import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset
from torchvision import transforms
from PIL import Image
import pandas as pd
import os
from datasets import load_dataset

def getArtistStr(release):
    r = ''
    if 'artists' not in release:
        return None
    for artist in release['artists']:
        artistName = artist['name']
        artistName = re.sub(r' \([0-9]*\)', '', artistName)
        r += artistName
        if artist['join'] != '':
            if artist['join'] != ',':
                r += ' '
            r += artist['join'] + ' '
    return r

def getGenreStr(release):
    genreList = []
    if 'genres' in release:
        genreList += release['genres']
    if 'styles' in release:
        genreList += release['styles']
    else:
        genreList = ['None']
    genreSubstitutions = {'Folk, World, & Country': "Folk / World / Country"}
    for i, genre in enumerate(genreList):
        if genre in genreSubstitutions:
            genreList[i] = genreSubstitutions[genre]
    #genreList = set(genreList)
    return ', '.join(genreList)

def getReleaseDescriptionStr(release):
    r = ''
    r += 'Artist: {}\n'.format(getArtistStr(release))
    r += 'Title: {}\n'.format(release['title'])
    r += 'Genre: {}\n'.format(getGenreStr(release))
    r += 'Year: {}\n'.format(release['year'])
    for track in release['tracklist']:
         r += '\t{position}: {title}\n'.format(**track)
    return r


def normalize_for_matching(text):
    """Normalize text for matching between datasets"""
    if not text:
        return ""
    # Convert to lowercase, remove spaces, and strip
    normalized = re.sub(r'\s+', '', text.lower().strip())
    # Remove common punctuation that might cause mismatches
    normalized = re.sub(r'[.,!?;:"\'()]', '', normalized)
    return normalized


def load_mard_data(metadata_path='mard/mard_metadata.json', reviews_path='mard/mard_reviews.json'):
    """
    Load MARD metadata and reviews data from JSON files.
    
    Returns:
        tuple: (metadata_dict, reviews_dict) where keys are amazon-id
    """
    print("Loading MARD metadata...")
    metadata_by_id = {}
    with open(metadata_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Loading metadata"):
            try:
                album = json.loads(line.strip())
                if 'amazon-id' in album and 'artist' in album and 'title' in album:
                    metadata_by_id[album['amazon-id']] = album
            except json.JSONDecodeError:
                continue
    
    print(f"Loaded {len(metadata_by_id)} albums from MARD metadata")
    
    print("Loading MARD reviews...")
    reviews_by_id = {}
    review_count = 0
    with open(reviews_path, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Loading reviews"):
            try:
                review = json.loads(line.strip())
                if 'amazon-id' in review:
                    amazon_id = review['amazon-id']
                    if amazon_id not in reviews_by_id:
                        reviews_by_id[amazon_id] = []
                    reviews_by_id[amazon_id].append(review)
                    review_count += 1
            except json.JSONDecodeError:
                continue
    
    print(f"Loaded {review_count} reviews for {len(reviews_by_id)} albums from MARD")
    return metadata_by_id, reviews_by_id


def create_discogs_to_mard_mapping(mard_metadata):
    """
    Create a mapping from normalized (artist, title) to MARD amazon-id
    for albums that exist in both datasets.
    """
    discogs_to_mard = {}
    
    for amazon_id, album in mard_metadata.items():
        artist_norm = normalize_for_matching(album['artist'])
        title_norm = normalize_for_matching(album['title'])
        key = (artist_norm, title_norm)
        
        # If multiple albums have the same normalized key, keep the first one
        if key not in discogs_to_mard:
            discogs_to_mard[key] = amazon_id
    
    print(f"Created mapping for {len(discogs_to_mard)} unique artist-title combinations")
    return discogs_to_mard


def createAlbumDescriptionDatasetFromMard(shuffle_seed=42):
    # Load MARD data
    mard_metadata, mard_reviews = load_mard_data()
    
    # Create mapping from normalized (artist, title) to amazon-id
    discogs_to_mard = create_discogs_to_mard_mapping(mard_metadata)
    
    seen_albums = set()  # Track unique artist-title combinations
    processed_count = 0
    duplicate_count = 0
    review_matches = 0
    total_reviews_added = 0
    
    # Get all release IDs and shuffle them for better data distribution
    all_release_ids = DiscogsDataset.getAllReleaseIds()
    if shuffle_seed is not None:
        random.seed(shuffle_seed)
        random.shuffle(all_release_ids)
        print(f"Shuffled {len(all_release_ids)} releases with seed {shuffle_seed}")
    
    # Store training data in memory first, then shuffle again before writing
    desc_training_data = []
    review_training_data = []
    with open('albumDescriptionDataset.jsonl', 'w') as desc_file, \
        open('albumReviewDataset.jsonl', 'w') as review_file:

        # First pass: collect all training data
        for release_id in tqdm(all_release_ids, desc="Processing releases"):
            release = DiscogsDataset.getRelease(release_id)
            if release is None:
                continue
            try:
                # Create unique identifier for this album
                artist_str = str(getArtistStr(release))
                title_str = str(release['title'])

                if not artist_str or not title_str:
                    continue

                # Normalize for comparison (lowercase, strip whitespace)
                album_key = (artist_str.lower().strip(), title_str.lower().strip())

                # Skip if we've already seen this album
                if album_key in seen_albums:
                    duplicate_count += 1
                    continue

                # Add to seen set
                seen_albums.add(album_key)

                # Generate release description string once
                releaseStr = getReleaseDescriptionStr(release)

                # Check language before doing more processing
                try:
                    language = langdetect.detect(releaseStr)
                    if language != 'en':
                        continue
                except:
                    # If language detection fails, skip
                    continue

                # Write album description dataset
                trainingJson = {'text': "### " + releaseStr}
                desc_file.write(json.dumps(trainingJson) + '\n')
                processed_count += 1

                # Check for matching reviews in MARD
                artist_norm = normalize_for_matching(artist_str)
                title_norm = normalize_for_matching(title_str)
                lookup_key = (artist_norm, title_norm)

                if lookup_key in discogs_to_mard:
                    amazon_id = discogs_to_mard[lookup_key]
                    
                    if amazon_id in mard_reviews:
                        # Found matching reviews, create training pairs
                        album_reviews = mard_reviews[amazon_id]
                        
                        for review in album_reviews:
                            # Use the review text field
                            if 'reviewText' in review and review['reviewText']:
                                review_text = review['reviewText'].strip()
                                
                                # Create training pair
                                review_training_json = {
                                    'input': releaseStr.strip(),
                                    'output': review_text,
                                    'metadata': {
                                        'amazon_id': amazon_id,
                                        'reviewer': review.get('reviewerName', 'Unknown'),
                                        'rating': review.get('overall', None),
                                        'summary': review.get('summary', '')
                                    }
                                }
                                review_file.write(json.dumps(review_training_json) + '\n')
                                total_reviews_added += 1
                        
                        if album_reviews:
                            review_matches += 1

                # Print progress every 10000 processed albums
                if processed_count % 10000 == 0:
                    tqdm.write(f"Processed {processed_count} unique albums, skipped {duplicate_count} duplicates, found {review_matches} albums with reviews, added {total_reviews_added} individual reviews")

            except Exception as e:
                print(f"Error processing release: {e}")
                traceback.print_exc()
    
    print(f"Final stats:")
    print(f"  - {processed_count} unique albums processed")
    print(f"  - {duplicate_count} duplicates skipped")
    print(f"  - {review_matches} albums matched with MARD reviews")
    print(f"  - {total_reviews_added} individual reviews added to dataset")
    print(f"Album description dataset saved to albumDescriptionDatasetFromMard.jsonl")
    print(f"Album review dataset saved to albumReviewDatasetFromMard.jsonl")


if __name__ == '__main__':
    createAlbumDescriptionDatasetFromMard()
