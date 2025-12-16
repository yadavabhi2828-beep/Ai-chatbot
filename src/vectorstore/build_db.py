import json
import numpy as np
import faiss

def build_db():
    input_file = "data/embedding data/arham_with_embeddings.json"
    index_file = "vectordb/arham_index.faiss"
    metadata_file = "vectordb/arham_metadata.json"
    
    print(f"Loading embeddings from {input_file}...")
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: {input_file} not found. Run embed_data.py first.")
        return

    if not data:
        print("Error: No data to index.")
        return
        
    # Extract dimensions
    sample_embedding = data[0].get('embedding')
    if not sample_embedding:
        print("Error: Chunk data missing 'embedding' field.")
        return
        
    dimension = len(sample_embedding)
    print(f"Vector dimension: {dimension}")
    print(f"Total items: {len(data)}")
    
    # Prepare data for FAISS (List of Vectors, List of Metadata)
    embeddings = []
    metadata_lookup = []
    
    for idx, item in enumerate(data):
        embeddings.append(item['embedding'])
        # Store metadata separately, mapped by index ID (0, 1, 2...)
        # We strip the embedding from metadata to save space/memory in the lookup file
        meta_item = {
            "id": idx,
            "chunk_id": item['id'],
            "text": item['text'],
            "meta": item['metadata']
        }
        metadata_lookup.append(meta_item)
        
    # Convert to Numpy (float32 required by FAISS)
    embeddings_np = np.array(embeddings).astype('float32')
    
    # Build Index
    # IndexFlatL2 = Exact Euclidean Distance Search (Good for <1M items)
    # IndexFlatIP = Inner Product (Use this for Cosine Similarity if vectors are normalized)
    # For RAG, Cosine Similarity (IP) is usually better.
    # We will use IP, but normalized vectors = Cosine Similarity.
    # Let's assume embeddings from OpenAI are normalized.
    
    index = faiss.IndexFlatL2(dimension) 
    index.add(embeddings_np)
    
    print(f"Index built with {index.ntotal} vectors.")
    
    # Save Index
    faiss.write_index(index, index_file)
    print(f"Saved FAISS index to {index_file}")
    
    # Save Metadata
    with open(metadata_file, 'w', encoding='utf-8') as f:
        json.dump(metadata_lookup, f, indent=4, ensure_ascii=False)
    print(f"Saved metadata lookup to {metadata_file}")
    
    print("Database build complete!")

if __name__ == "__main__":
    build_db()
