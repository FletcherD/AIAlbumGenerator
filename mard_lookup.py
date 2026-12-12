import json
from typing import List, Dict, Optional

def load_mard_data(metadata_path: str = "mard/mard_metadata.json", 
                   reviews_path: str = "mard/mard_reviews.json") -> tuple:
    """
    Load MARD metadata and reviews data from JSON files.
    
    Returns:
        tuple: (metadata_dict, reviews_dict) where metadata_dict maps amazon-id to album info
               and reviews_dict maps amazon-id to list of reviews
    """
    # Load metadata
    metadata_by_id = {}
    with open(metadata_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                album = json.loads(line.strip())
                if 'amazon-id' in album:
                    metadata_by_id[album['amazon-id']] = album
            except json.JSONDecodeError:
                continue
    
    # Load reviews and group by amazon-id
    reviews_by_id = {}
    with open(reviews_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                review = json.loads(line.strip())
                if 'amazon-id' in review:
                    amazon_id = review['amazon-id']
                    if amazon_id not in reviews_by_id:
                        reviews_by_id[amazon_id] = []
                    reviews_by_id[amazon_id].append(review)
            except json.JSONDecodeError:
                continue
    
    return metadata_by_id, reviews_by_id

def find_album_reviews(artist: str, album_title: str, 
                      metadata_path: str = "mard/mard_metadata.json",
                      reviews_path: str = "mard/mard_reviews.json") -> List[Dict]:
    """
    Find all music reviews for an album given the artist and album title.
    
    Args:
        artist: The artist name to search for
        album_title: The album title to search for
        metadata_path: Path to the metadata JSON file
        reviews_path: Path to the reviews JSON file
    
    Returns:
        List of review dictionaries for the matching album, or empty list if not found
    """
    metadata_by_id, reviews_by_id = load_mard_data(metadata_path, reviews_path)
    
    # Normalize search terms for better matching
    artist_lower = artist.lower().strip()
    title_lower = album_title.lower().strip()
    
    # Find matching album(s)
    matching_amazon_ids = []
    for amazon_id, album in metadata_by_id.items():
        if ('artist' in album and 'title' in album and
            album['artist'].lower().strip() == artist_lower and 
            album['title'].lower().strip() == title_lower):
            matching_amazon_ids.append(amazon_id)
    
    # Collect all reviews for matching albums
    all_reviews = []
    for amazon_id in matching_amazon_ids:
        if amazon_id in reviews_by_id:
            all_reviews.extend(reviews_by_id[amazon_id])
    
    return all_reviews

def search_albums_by_artist(artist: str, 
                           metadata_path: str = "mard/mard_metadata.json") -> List[Dict]:
    """
    Find all albums by a given artist.
    
    Args:
        artist: The artist name to search for
        metadata_path: Path to the metadata JSON file
    
    Returns:
        List of album metadata dictionaries for the matching artist
    """
    metadata_by_id, _ = load_mard_data(metadata_path)
    
    artist_lower = artist.lower().strip()
    matching_albums = []
    
    for album in metadata_by_id.values():
        if ('artist' in album and 
            album['artist'].lower().strip() == artist_lower):
            matching_albums.append(album)
    
    return matching_albums

# Example usage
if __name__ == "__main__":
    # Example: Find reviews for Green Day's "Kerplunk!"
    reviews = find_album_reviews("Jello Biafra", "Become the Media")
    print(f"Found {len(reviews)} reviews")
    
    for i, review in enumerate(reviews[:3]):  # Show first 3 reviews
        print(f"\nReview {i+1}:")
        print(f"Reviewer: {review.get('reviewerName', 'Anonymous')}")
        print(f"Rating: {review.get('overall', 'N/A')}/5")
        print(f"Summary: {review.get('summary', 'No summary')}")
        print(f"Review: {review.get('reviewText', 'No review text')[:200]}...")
