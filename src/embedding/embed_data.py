import json
import os
import sys
def embed_data():
    input_file = "data/processed data/arham_rag_ready_chunks.json"
    output_file = "data/embedding data/arham_with_embeddings.json"
    
    model_name = "nomic-embed-text"
    
    # Remove OpenRouter check
    # Check if Ollama is running (optional check, or just try-except request)
    print(f"Using local Ollama model: {model_name}...")
    
    print(f"Loading data from {input_file}...")
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: {input_file} not found.")
        return

    BATCH_SIZE = 10
    embedded_data = []
    
    total_chunks = len(data)
    print(f"Generating embeddings for {total_chunks} chunks...")

    import requests

    def get_ollama_embedding(text, model="nomic-embed-text"):
        url = "http://localhost:11434/api/embeddings"
        payload = {
            "model": model,
            "prompt": text
        }
        try:
            response = requests.post(url, json=payload)
            response.raise_for_status()
            return response.json()["embedding"]
        except Exception as e:
            print(f"Error calling Ollama: {e}")
            raise

    for i in range(0, total_chunks, BATCH_SIZE):
        batch = data[i:i + BATCH_SIZE]
        
        print(f"  Processing batch {i} to {min(i + BATCH_SIZE, total_chunks)}...")
        
        try:
            for item in batch:
                embedding = get_ollama_embedding(item['text'], model=model_name)
                item['embedding'] = embedding
                embedded_data.append(item)
                
        except Exception as e:
            print(f"Error generating embedding for batch starting at {i}: {e}")
            print("Ensure Ollama is running and you have pulled 'nomic-embed-text'")
            sys.exit(1)

    print(f"Embedding complete. {len(embedded_data)} items processed.")
    print(f"Saving to {output_file}...")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(embedded_data, f, indent=4, ensure_ascii=False)
        
    print("Done!")

if __name__ == "__main__":
    embed_data()
