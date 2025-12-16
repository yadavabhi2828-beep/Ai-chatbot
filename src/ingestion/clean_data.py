import json
import re
import numpy as np
from urllib.parse import urlparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def clean_arham_data():
    # Config
    INPUT_FILE = "data/raw data/arham_full_data.json"
    OUTPUT_FILE = "data/processed data/arham_cleaned_data.json"
    
    print(f"Loading data from {INPUT_FILE}...")
    try:
        with open(INPUT_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: {input_file} not found.")
        return

    print(f"Total raw items: {len(data)}")
    
    # --- Keep Stats ---
    stats = {
        "url_whitelist_fail": 0,
        "too_short": 0,
        "low_density": 0,
        "low_relevance": 0,
        "semantic_duplicate": 0,
        "kept": 0
    }

    # 1. First Pass: Hard Filters (URL & Density)
    # -------------------------------------------
    kept_items = []
    
    # URL Whitelist Keywords
    url_keywords = ["treatment", "therapy", "pain", "physio", "service", "faq", "about", "contact"]
    # "blog" is conditional on length, handled below
    
    unique_urls = set()

    for item in data:
        url = item.get('url', '').lower()
        title = item.get('title', '')
        body_text_list = item.get('body_text', [])
        full_text = " ".join(body_text_list).strip()
        
        # Deduplication (Basic URL)
        if url in unique_urls:
            continue
        unique_urls.add(url)
        
        # BYPASS FILTERS for Manual Entries
        if "manual_entry" in url.lower():
            item['_full_text'] = full_text
            kept_items.append(item)
            continue

        # A. URL Keyword Filter
        has_keyword = any(k in url for k in url_keywords)
        is_blog = "blog" in url
        
        if not (has_keyword or is_blog):
            stats["url_whitelist_fail"] += 1
            # print(f"Dropped (URL Keyword): {url}")
            continue

        # B. Density & Length Filters
        words = full_text.split()
        word_count = len(words)
        
        # Strict length for blogs, slightly lenient for core pages but user said >200 generally
        min_words = 200
        if word_count < min_words:
            stats["too_short"] += 1
            # print(f"Dropped (Short {word_count}): {url}")
            continue
            
        # Unique Word Ratio
        if word_count > 0:
            unique_ratio = len(set(words)) / word_count
            if unique_ratio <= 0.25:
                stats["low_density"] += 1
                print(f"Dropped (Low Density {unique_ratio:.2f}): {url}")
                continue
        
        # Store for Second Pass
        item['_full_text'] = full_text # Temp storage
        kept_items.append(item)

    print(f"Items after hard filters: {len(kept_items)}")

    if not kept_items:
        print("No items survived hard filters.")
        return

    # 2. Second Pass: Semantic Analysis (TF-IDF)
    # ------------------------------------------
    
    # Prepare Corpus
    corpus = [item['_full_text'] for item in kept_items]
    
    # Initialize TF-IDF
    vectorizer = TfidfVectorizer(stop_words='english', min_df=2)
    try:
        tfidf_matrix = vectorizer.fit_transform(corpus)
    except ValueError:
        print("Not enough text data for TF-IDF.")
        return

    # C. Topic Relevance
    # Construct a query vector for "physiotherapy context"
    query_terms = "physiotherapy treatment pain rehabilitation physical therapy clinic"
    query_vec = vectorizer.transform([query_terms])
    
    relevance_scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    
    high_relevance_items = []
    
    for idx, item in enumerate(kept_items):
        score = relevance_scores[idx]
        if score < 0.05: # Very low relevance threshold
            stats["low_relevance"] += 1
            print(f"Dropped (Irrelevant {score:.3f}): {item['url']}")
        else:
            item['_tfidf_idx'] = idx # Track index in original matrix (careful with subsets)
            item['_relevance'] = score
            high_relevance_items.append(item)

    # Re-calculate matrix for just the relevant items for clustering (simplified: reuse old matrix indices)
    # Actually, easier to just compute similarity on the full set and filter indexes
    
    # D. Clustering / Deduplication
    final_items = []
    dropped_indices = set()
    
    # Compute full pairwise similarity
    # We map back: high_relevance_items[i] -> raw text index
    
    relevant_indices = [item['_tfidf_idx'] for item in high_relevance_items]
    if not relevant_indices:
        print("No relevant items found.")
        return
        
    sub_matrix = tfidf_matrix[relevant_indices]
    similarity_matrix = cosine_similarity(sub_matrix)
    
    # Greedy deduplication
    for i in range(len(high_relevance_items)):
        if i in dropped_indices:
            continue
            
        # This item is kept
        final_items.append(high_relevance_items[i])
        
        # Check for duplicates in the rest
        for j in range(i + 1, len(high_relevance_items)):
            if j in dropped_indices:
                continue
            
            sim = similarity_matrix[i, j]
            if sim > 0.85: # Threshold for "Semantic Duplicate"
                dropped_indices.add(j)
                stats["semantic_duplicate"] += 1
                base_url = high_relevance_items[i]['url']
                dup_url = high_relevance_items[j]['url']
                print(f"Dropped (Semantic Dup of {base_url}): {dup_url} (Sim: {sim:.2f})")

    # Clean up temp keys
    for item in final_items:
        item.pop('_full_text', None)
        item.pop('_tfidf_idx', None)
        item.pop('_relevance', None)

    stats["kept"] = len(final_items)

    print("\n--------------------------------")
    print(f"Cleaning Statistics:")
    print(f"  - Dropped (URL Keyword): {stats['url_whitelist_fail']}")
    print(f"  - Dropped (Too Short <200): {stats['too_short']}")
    print(f"  - Dropped (Low Density <0.25): {stats['low_density']}")
    print(f"  - Dropped (Low Relevance): {stats['low_relevance']}")
    print(f"  - Dropped (Semantic Duplicate): {stats['semantic_duplicate']}")
    print(f"  - Kept: {stats['kept']}")
    print("--------------------------------")
    print(f"Saving to {OUTPUT_FILE}...")
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(final_items, f, indent=4, ensure_ascii=False)
        
    print("Done!")

if __name__ == "__main__":
    clean_arham_data()
