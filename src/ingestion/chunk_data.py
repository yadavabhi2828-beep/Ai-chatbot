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
    
    CHUNK_SIZE = 350 # Approx 60 words (User requested 250-350)
    OVERLAP = 50     # User requested 30-50
    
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
                                "headings": headings, # NEW: Added headings for context
                                "category": category, 
                                "tags": tags,         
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

    print("Injecting Static Knowledge Chunk (General Pediatric)...")
    static_chunk_peds = {
        "id": "STATIC_INFO_2",
        "url": "https://www.arhamphysio.com/services/pediatric-physiotherapy",
        "text": "Title: General Pediatric Physiotherapy Services\nContent: Arham Physiotherapy provides specialized pediatric care for children to improve mobility and independence. Services focus on enhancing gross motor skills, balance, coordination, strength, and achieving developmental milestones. We use age-appropriate play therapy and exercises to ensure the child feels comfortable. Early intervention supports optimal physical development and prevents long-term issues.",
        "metadata": {
            "source": "STATIC_HARDCODED",
            "title": "General Pediatric Physiotherapy",
            "date": "2024-05-18",
            "tags": ["pediatric", "children", "kids", "motor skills", "development"],
            "headings": ["Pediatric Care", "Child Development"],
            "char_count": 300
        }
    }
    chunks.append(static_chunk_peds)
    stats["kept"] += 1

    print("Injecting Static Knowledge Chunk (General Neuro)...")
    static_chunk_neuro = {
        "id": "STATIC_INFO_3",
        "url": "https://www.arhamphysio.com/services/neuro-physiotherapy",
        "text": "Title: General Neuro Physiotherapy Services\nContent: Arham Physiotherapy provides neurological rehabilitation for various conditions affecting the nervous system. The service focuses on restoring function, mobility, and independence. We assist patients with neurological impairments to regain motor control and improve quality of life directly related to physical function.",
        "metadata": {
            "source": "STATIC_HARDCODED",
            "title": "General Neuro Physiotherapy",
            "date": "2024-05-18",
            "tags": ["neuro", "neurological", "brain", "nerves", "stroke", "parkinsons"],
            "headings": ["Neuro Rehab", "Nervous System"],
            "char_count": 300
        }
    }
    chunks.append(static_chunk_neuro)
    stats["kept"] += 1

    print("Injecting Static Knowledge Chunk (General Recovery)...")
    static_chunk_recovery = {
        "id": "STATIC_INFO_4",
        "url": "https://www.arhamphysio.com/faq/recovery-time",
        "text": "Title: General Recovery Time FAQ\nContent: Recovery time in physiotherapy varies significantly for every patient. Improvement depends on factors such as the severity of the condition, chronicity, and patient adherence to the treatment plan. There is no fixed timeline for recovery.",
        "metadata": {
            "source": "STATIC_HARDCODED",
            "title": "General Recovery Timeline",
            "date": "2024-05-18",
            "tags": ["recovery", "time", "how long", "duration", "timeline"],
            "headings": ["Recovery Time", "FAQ"],
            "char_count": 200
        }
    }
    chunks.append(static_chunk_recovery)
    stats["kept"] += 1

    print("Injecting Static Knowledge Chunk (Knee Pain)...")
    static_chunk_knee = {
        "id": "STATIC_INFO_5",
        "url": "https://www.arhamphysio.com/services/knee-pain",
        "text": "Title: Knee Pain Treatment Services\nContent: Arham Physiotherapy offers specialized treatment for knee pain, including osteoarthritis and ligament injuries. Our approach includes strengthening exercises, manual therapy, dry needling, and electrotherapy to reduce pain and improve joint mobility. We focus on restoring function and preventing future injuries.",
        "metadata": {
            "source": "STATIC_HARDCODED",
            "title": "Knee Pain Physiotherapy",
            "date": "2024-05-18",
            "tags": ["knee", "pain", "osteoarthritis", "ligament", "acl", "meniscus"],
            "headings": ["Knee Rehab", "Ortho"],
            "char_count": 300
        }
    }
    chunks.append(static_chunk_knee)
    stats["kept"] += 1

    print("Injecting Static Knowledge Chunk (Back Pain)...")
    static_chunk_back = {
        "id": "STATIC_INFO_6",
        "url": "https://www.arhamphysio.com/services/back-pain",
        "text": "Title: Back Pain Treatment Services\nContent: Arham Physiotherapy offers specialized back pain treatment for conditions like sciatica, herniated discs, and muscle spasms. Our rehabilitation program includes spinal mobilization, manual therapy, core strengthening exercises, and ergonomic corrections to restore spine health and mobility.",
        "metadata": {
            "source": "STATIC_HARDCODED",
            "title": "Back Pain Physiotherapy",
            "date": "2024-05-18",
            "tags": ["back", "pain", "sciatica", "spine", "disc", "lumbar"],
            "headings": ["Spine Rehab", "Ortho"],
            "char_count": 300
        }
    }
    chunks.append(static_chunk_back)
    stats["kept"] += 1
    
    print(f"  - Final Chunks: {stats['kept']}")
    print(f"Saving to {output_file}...")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=4, ensure_ascii=False)
        
    print("Done!")

if __name__ == "__main__":
    chunk_arham_data()
