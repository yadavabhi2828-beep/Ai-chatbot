import json
import numpy as np
import faiss
import os
import sys
from openai import OpenAI

def search_db(query):
    index_file = "arham_index.faiss"
    metadata_file = "arham_metadata.json"
    
    # Check API Key
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        api_key = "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" # User provided key
        
    if not api_key:
        print("Error: OPENROUTER_API_KEY not set. Cannot embed query.")
        return

    # Load resources
    try:
        index = faiss.read_index(index_file)
        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
    except FileNotFoundError:
        print("Error: Index or metadata not found. Run build_db.py first.")
        return

    # Embed Query
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    try:
        # print(f"Embedding query: '{query}'...")
        res = client.embeddings.create(
            input=[query],
            model="text-embedding-3-small"
        )
        query_vec = res.data[0].embedding
    except Exception as e:
        print(f"Embedding error: {e}")
        return

    # Search
    query_np = np.array([query_vec]).astype('float32')
    k = 3 # Top 3 results
    distances, indices = index.search(query_np, k)
    
    print(f"\nSearch Results for: '{query}'\n" + "="*40)
    
    for i in range(k):
        idx = indices[0][i]
        dist = distances[0][i]
        
        if idx < 0: continue # No result
        
        item = metadata[idx]
        print(f"\n[Result {i+1}] (Distance: {dist:.4f})")
        print(f"Source: {item['meta']['source']}")
        print(f"Type: {item['meta']['category']}")
        print(f"Tags: {item['meta']['tags']}")
        print("-" * 20)
        print(f"{item['text'][:300]}...") # Print preview
        print("\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 search_db.py 'your query here'")
    else:
        query = sys.argv[1]
        search_db(query)
