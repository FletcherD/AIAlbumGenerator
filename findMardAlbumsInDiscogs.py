#!/usr/bin/env python3
"""
Script to find albums from MARD dataset in Discogs and add missing ones to the database.

This script:
1. Reads the MARD metadata from mard/mard_metadata.json
2. For each album, searches Discogs by artist and title
3. Checks if each result is already in our database
4. If not, fetches the release data from Discogs and adds it to the database
"""

import json
import time
from typing import List, Dict, Optional
from tqdm import tqdm

import discogsApi
import DiscogsDataset

# Just for when it gets interrupted
START_ALBUM = 0

def load_mard_albums(metadata_path: str = 'mard/mard_metadata.json') -> List[Dict[str, str]]:
    """Load album data from MARD metadata JSON file."""
    albums = []
    
    try:
        with open(metadata_path, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc="Loading MARD albums"):
                try:
                    album_data = json.loads(line.strip())
                    
                    # Extract relevant fields, ensuring we have artist and title
                    if 'artist' in album_data and 'title' in album_data:
                        albums.append({
                            'artist': album_data['artist'],
                            'album': album_data['title'],
                            'year_released': album_data.get('first-release-year'),
                            'amazon_id': album_data.get('amazon-id'),
                            'label': album_data.get('label'),
                            'root_genre': album_data.get('root-genre'),
                            'mbid': album_data.get('release-mbid')
                        })
                except json.JSONDecodeError:
                    continue
                    
    except Exception as e:
        print(f"Error loading MARD metadata: {e}")
        return []
    
    print(f"Loaded {len(albums)} albums from MARD dataset")
    return albums


def search_and_add_album(artist: str, album: str, year: Optional[str] = None, 
                        amazon_id: Optional[str] = None) -> int:
    """
    Search for an album in Discogs and add missing releases to the database.
    
    Args:
        artist: Artist name
        album: Album title
        year: Release year (optional, for verification)
        amazon_id: Amazon ID from MARD (for reference)
        
    Returns:
        Number of new releases added to the database
    """
    print(f"Searching for: {artist} - {album}")
    if amazon_id:
        print(f"  Amazon ID: {amazon_id}")
    
    # Search Discogs for the album
    search_results = discogsApi.searchReleaseByArtistAndTitle(artist, album)
    
    if not search_results:
        print(f"  No results found for {artist} - {album}")
        return 0
    
    added_count = 0
    
    # Process search results (limit to top 3 to avoid too many API calls)
    for result in tqdm(search_results[:1], desc=f"Processing {artist} - {album}", leave=False):
        if 'id' not in result:
            continue
            
        release_id = result['id']
        
        # Check if we already have this release in our database
        existing_release = DiscogsDataset.getRelease(release_id)
        
        if existing_release is not None:
            tqdm.write(f"  Release {release_id} already in database")
            continue
        
        # Fetch full release data from Discogs
        tqdm.write(f"  Fetching release {release_id} from Discogs...")
        try:
            release_data = discogsApi.getReleaseInfo(release_id)
            
            # Check if we got valid data
            if 'message' in release_data:
                tqdm.write(f"  Error fetching release {release_id}: {release_data['message']}")
                continue
            
            # Add to database
            DiscogsDataset.addRelease(release_id, release_data)
            tqdm.write(f"  Added release {release_id} to database: {release_data.get('title', 'Unknown Title')}")
            added_count += 1
            
        except Exception as e:
            tqdm.write(f"  Error processing release {release_id}: {e}")
            continue
    
    return added_count


def filter_unique_albums(albums: List[Dict]) -> List[Dict]:
    """
    Filter out duplicate albums based on artist and title combination.
    Keep the first occurrence of each unique album.
    """
    seen = set()
    unique_albums = []
    
    for album in albums:
        # Create a key based on normalized artist and album name
        key = (album['artist'].lower().strip(), album['album'].lower().strip())
        if key not in seen:
            seen.add(key)
            unique_albums.append(album)
    
    print(f"Filtered {len(albums)} albums down to {len(unique_albums)} unique albums")
    return unique_albums


def main():
    """Main function to process all MARD albums."""
    print("Loading MARD album data...")
    albums = load_mard_albums()
    
    if not albums:
        print("No MARD album data found. Exiting.")
        return
    
    # Filter out duplicates
    unique_albums = filter_unique_albums(albums)
    
    print(f"Found {len(unique_albums)} unique albums in MARD dataset")
    
    total_added = 0
    processed = 0
    
    # Create main progress bar
    albums_to_process = unique_albums[START_ALBUM:]
    pbar = tqdm(albums_to_process, desc="Processing albums", unit="album")
    
    for album_data in pbar:
        artist = album_data['artist']
        album = album_data['album']
        year = album_data['year_released']
        amazon_id = album_data['amazon_id']
        
        # Update progress bar description
        pbar.set_description(f"Processing: {artist} - {album}"[:60] + "...")
        
        try:
            added = search_and_add_album(artist, album, year, amazon_id)
            total_added += added
            processed += 1
            
            # Update progress bar postfix with stats
            pbar.set_postfix({
                'Added': total_added,
                'Processed': processed
            })
            
        except KeyboardInterrupt:
            tqdm.write("\nInterrupted by user. Exiting...")
            break
        except Exception as e:
            tqdm.write(f"Error processing {artist} - {album}: {e}")
            continue
    
    print(f"\nCompleted! Processed {processed} albums, added {total_added} new releases to database.")


if __name__ == "__main__":
    main()
