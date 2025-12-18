import json
import hashlib
import re

def normalize_text(text):
    """Normalize text for consistent hashing/comparison."""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_jaccard_sim(str1, str2):
    """Calculate Jaccard similarity between two strings."""
    a = set(str1.split()) 
    b = set(str2.split())
    if not a or not b: return 0.0
    c = a.intersection(b)
    return float(len(c)) / (len(a) + len(b) - len(c))

def extract_metadata(url, text):
    """Infer category and extract tags."""
    url_lower = url.lower()
    text_lower = text.lower()
    
    # 1. Determine Category
    if "/services/" in url_lower:
        category = "Service"
    elif "/blog/" in url_lower:
        category = "Blog"
    elif "/faq" in url_lower or "frequently-asked-questions" in url_lower:
        category = "FAQ"
    elif "contact" in url_lower:
        category = "Contact"
    elif "about" in url_lower:
        category = "About"
    else:
        category = "General"
        
    # 2. Extract Tags (Taxonomy)
    # Define a simple medical taxonomy relevant to the site
    taxonomy = [
        "knee", "back", "neck", "shoulder", "hip", "ankle", "wrist",
        "pain", "sports injury", "fracture", "post-surgery", "rehabilitation",
        "pediatric", "women's health", "neurological", "stroke", "paralysis",
        "weight loss", "nutrition", "exercise", "yoga", "ergonomics",
        "dry needling", "cupping", "taping", "manual therapy", "laser"
    ]
    
    found_tags = [tag for tag in taxonomy if tag in text_lower]
    
    return category, found_tags

def chunk_arham_data():
    input_file = "data/processed data/arham_cleaned_data.json"
    output_file = "data/processed data/arham_rag_ready_chunks.json"
    
    CHUNK_SIZE = 1500 # Approx 300 words
    OVERLAP = 300
    
    print(f"Loading data from {input_file}...")
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: {input_file} not found.")
        return

    print(f"Total pages: {len(data)}")
    
    chunks = []
    seen_hashes = set()
    stats = {"exact_dup": 0, "fuzzy_dup": 0, "kept": 0}
    processed_chunks = []
    
    for item in data:
        url = item.get('url', '')
        title = item.get('title', '')
        headings = item.get('headings', [])
        body_text_list = item.get('body_text', [])
        
        full_text = f"Title: {title}\n"
        if headings:
            full_text += f"Context: {', '.join(headings[:5])}\n"
        full_text += f"Content: {' '.join(body_text_list)}"
        
        text_len = len(full_text)
        start = 0
        
        while start < text_len:
            end = start + CHUNK_SIZE
            
            if end < text_len:
                search_limit = int(CHUNK_SIZE * 0.1)
                for i in range(search_limit):
                    if full_text[end - i] == ' ':
                        end = end - i
                        break
            
            chunk_text = full_text[start:end].strip()
            
            if chunk_text:
                norm_text = normalize_text(chunk_text)
                
                # Deduplication
                chunk_hash = hashlib.md5(norm_text.encode('utf-8')).hexdigest()
                if chunk_hash in seen_hashes:
                    stats["exact_dup"] += 1
                else:
                    is_fuzzy_dup = False
                    # Optimization: Limit lookback to last 50 chunks for speed if dataset grows
                    lookback_limit = 50 
                    check_list = processed_chunks[-lookback_limit:] if len(processed_chunks) > lookback_limit else processed_chunks
                    
                    for exist_c in check_list:
                        if get_jaccard_sim(norm_text, exist_c["norm"]) > 0.90:
                            is_fuzzy_dup = True
                            stats["fuzzy_dup"] += 1
                            break
                    
                    if not is_fuzzy_dup:
                        # METADATA ENRICHMENT
                        category, tags = extract_metadata(url, chunk_text)
                        
                        chunk_record = {
                            "id": f"{url}_{start}",
                            "text": chunk_text,
                            "metadata": {
                                "source": url,
                                "title": title,
                                "category": category, # NEW
                                "tags": tags,         # NEW
                                "char_count": len(chunk_text)
                            }
                        }
                        chunks.append(chunk_record)
                        seen_hashes.add(chunk_hash)
                        processed_chunks.append({"norm": norm_text})
                        stats["kept"] += 1
            
            if end >= text_len:
                break
            start = end - OVERLAP

    print(f"\nChunking, Dedup & Tagging Complete.")
    print(f"  - Dropped (Exact Dup): {stats['exact_dup']}")
    print(f"  - Dropped (Fuzzy Dup): {stats['fuzzy_dup']}")
    
    # --- STATIC INJECTION ---
    print("Injecting Static Knowledge Chunk (Address/Timings)...")
    static_chunk = {
        "id": "STATIC_INFO_1",
        "url": "https://www.arhamphysio.com/contact/",
        "text": "Title: Contact Information, Address & Timings - Arham Physiotherapy\nContent: \nAddress: 212, 2nd Floor, Akshar Arcade, near Devasya International School, Naroda, New India Colony, Nikol, Ahmedabad, Gujarat 382330.\nTimings: Monday to Saturday: 09:00 AM – 01:00 PM and 04:00 PM – 08:00 PM. Sunday: Closed.\nContact Number: +91-9876543210.\nLocation: Nikol, East Ahmedabad.",
        "metadata": {
            "source": "STATIC_HARDCODED",
            "title": "Contact Info",
            "date": "2024-05-18",
            "tags": ["address", "timing", "location", "contact", "phone", "hours"],
            "char_count": 250
        }
    }
    chunks.append(static_chunk)
    stats["kept"] += 1
    
    print(f"  - Final Chunks: {stats['kept']}")
    print(f"Saving to {output_file}...")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=4, ensure_ascii=False)
        
    print("Done!")

if __name__ == "__main__":
    chunk_arham_data()
