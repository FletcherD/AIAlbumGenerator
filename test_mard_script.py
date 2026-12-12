#!/usr/bin/env python3
"""
Test script to verify the MARD album loading functionality.
"""

from findMardAlbumsInDiscogs import load_mard_albums, filter_unique_albums

def test_mard_loading():
    """Test loading and filtering MARD albums."""
    print("Testing MARD album loading...")
    
    albums = load_mard_albums()
    
    if not albums:
        print("No albums loaded!")
        return
    
    print(f"Loaded {len(albums)} albums")
    
    # Show first few albums
    print("\nFirst 5 albums:")
    for i, album in enumerate(albums[:5]):
        print(f"{i+1}. {album['artist']} - {album['album']} ({album['year_released']})")
        print(f"   Genre: {album['root_genre']}, Label: {album['label']}")
    
    # Test filtering
    unique_albums = filter_unique_albums(albums)
    print(f"\nAfter filtering: {len(unique_albums)} unique albums")
    
    # Show some stats
    artists = set(album['artist'] for album in unique_albums)
    genres = set(album['root_genre'] for album in unique_albums if album['root_genre'])
    
    print(f"Unique artists: {len(artists)}")
    print(f"Unique genres: {len(genres)}")
    
    # Show some sample unique albums
    print("\nSample unique albums:")
    for album in unique_albums[:10]:
        print(f"- {album['artist']} - {album['album']}")

if __name__ == "__main__":
    test_mard_loading()