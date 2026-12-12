#!/usr/bin/env python3
"""
Analyze token lengths in datasets to determine optimal max_length for GPT-2 training
"""
import json
import numpy as np
from transformers import GPT2Tokenizer
from tqdm import tqdm
import os

def analyze_dataset_lengths(dataset_path, tokenizer, dataset_name):
    """Analyze token lengths for a JSONL dataset"""
    print(f"\nAnalyzing {dataset_name}...")
    
    if not os.path.exists(dataset_path):
        print(f"Dataset {dataset_path} not found!")
        return None
    
    token_lengths = []
    char_lengths = []
    
    with open(dataset_path, 'r') as f:
        lines = f.readlines()
    
    for line in tqdm(lines, desc=f"Processing {dataset_name}"):
        try:
            data = json.loads(line.strip())
            
            # Get text content based on dataset format
            if 'text' in data:
                text = data['text']
            elif 'note' in data:
                text = data['note']
            elif 'input' in data and 'output' in data:
                # For review dataset, combine input and output
                text = data['input'] + data['output']
            else:
                continue
            
            # Tokenize and get lengths
            tokens = tokenizer.encode(text)
            token_lengths.append(len(tokens))
            char_lengths.append(len(text))
            
        except json.JSONDecodeError:
            continue
    
    if not token_lengths:
        print(f"No valid data found in {dataset_name}")
        return None
    
    # Calculate statistics
    stats = {
        'count': len(token_lengths),
        'min_tokens': np.min(token_lengths),
        'max_tokens': np.max(token_lengths),
        'mean_tokens': np.mean(token_lengths),
        'median_tokens': np.median(token_lengths),
        'std_tokens': np.std(token_lengths),
        'percentile_90': np.percentile(token_lengths, 90),
        'percentile_95': np.percentile(token_lengths, 95),
        'percentile_99': np.percentile(token_lengths, 99),
        'min_chars': np.min(char_lengths),
        'max_chars': np.max(char_lengths),
        'mean_chars': np.mean(char_lengths),
        'token_lengths': token_lengths,
        'char_lengths': char_lengths
    }
    
    return stats

def print_stats(stats, dataset_name):
    """Print formatted statistics"""
    print(f"\n{dataset_name} Statistics:")
    print("=" * 50)
    print(f"Total samples: {stats['count']:,}")
    print(f"Token length range: {stats['min_tokens']} - {stats['max_tokens']}")
    print(f"Mean token length: {stats['mean_tokens']:.1f}")
    print(f"Median token length: {stats['median_tokens']:.1f}")
    print(f"Std deviation: {stats['std_tokens']:.1f}")
    print(f"90th percentile: {stats['percentile_90']:.0f} tokens")
    print(f"95th percentile: {stats['percentile_95']:.0f} tokens")
    print(f"99th percentile: {stats['percentile_99']:.0f} tokens")
    print(f"Character length range: {stats['min_chars']} - {stats['max_chars']}")
    print(f"Mean character length: {stats['mean_chars']:.1f}")

def recommend_max_length(stats, dataset_name):
    """Recommend optimal max_length based on statistics"""
    print(f"\n{dataset_name} Recommendations:")
    print("=" * 50)
    
    # Calculate percentage of data that would be truncated at different lengths
    token_lengths = np.array(stats['token_lengths'])
    
    recommended_lengths = [256, 512, 768, 1024, 1536, 2048]
    
    for length in recommended_lengths:
        truncated_pct = (token_lengths > length).mean() * 100
        print(f"Max length {length:4d}: {truncated_pct:5.1f}% truncated")
    
    # Smart recommendation based on data distribution
    p95 = stats['percentile_95']
    p90 = stats['percentile_90']
    
    if p95 <= 256:
        recommended = 256
        reason = "95th percentile fits in 256 tokens"
    elif p95 <= 512:
        recommended = 512
        reason = "95th percentile fits in 512 tokens"
    elif p90 <= 512:
        recommended = 512
        reason = "90th percentile fits in 512 tokens, good balance"
    elif p95 <= 1024:
        recommended = 1024
        reason = "95th percentile fits in 1024 tokens"
    else:
        recommended = 1024
        reason = "1024 is practical limit, will truncate longest samples"
    
    print(f"\nRecommended max_length: {recommended}")
    print(f"Reason: {reason}")
    
    return recommended

def create_text_histogram(token_lengths, name, bins=20):
    """Create a simple text-based histogram"""
    print(f"\n{name} Token Length Distribution:")
    print("-" * 40)
    
    # Create bins
    min_len = min(token_lengths)
    max_len = max(token_lengths)
    bin_width = (max_len - min_len) / bins
    
    # Count tokens in each bin
    bin_counts = [0] * bins
    for length in token_lengths:
        bin_idx = min(int((length - min_len) / bin_width), bins - 1)
        bin_counts[bin_idx] += 1
    
    # Find max count for scaling
    max_count = max(bin_counts)
    scale = 50 / max_count if max_count > 0 else 1
    
    # Print histogram
    for i in range(bins):
        bin_start = min_len + i * bin_width
        bin_end = min_len + (i + 1) * bin_width
        bar_length = int(bin_counts[i] * scale)
        bar = "█" * bar_length
        print(f"{bin_start:6.0f}-{bin_end:6.0f}: {bar} ({bin_counts[i]})")
    
    print()

def main():
    """Main analysis function"""
    print("Loading GPT-2 tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
    
    # Define datasets to analyze
    datasets = {
        'Album Descriptions': 'albumDescriptionDataset.jsonl',
        'Album Reviews': 'albumReviewDataset.jsonl'
    }
    
    all_stats = {}
    recommendations = {}
    
    # Analyze each dataset
    for name, path in datasets.items():
        stats = analyze_dataset_lengths(path, tokenizer, name)
        if stats:
            all_stats[name] = stats
            print_stats(stats, name)
            recommendations[name] = recommend_max_length(stats, name)
    
    # Create text histograms
    for name, stats in all_stats.items():
        if stats:
            create_text_histogram(stats['token_lengths'], name)
    
    # Summary recommendations
    print("\n" + "="*60)
    print("SUMMARY RECOMMENDATIONS")
    print("="*60)
    
    for name, rec in recommendations.items():
        print(f"{name}: max_length = {rec}")
    
    # Additional training tips
    print("\nTraining Tips:")
    print("-" * 30)
    print("• Use shorter max_length for faster training and lower memory usage")
    print("• Consider the 90th-95th percentile as a good balance")
    print("• Very long sequences may indicate data quality issues")
    print("• Batch size should be reduced if max_length is increased")
    print("• Monitor truncation during training - high truncation may hurt quality")

if __name__ == "__main__":
    main()