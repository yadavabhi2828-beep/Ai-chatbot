import json
import os
import sys
from openai import OpenAI

def embed_data():
    input_file = "arham_rag_ready_chunks.json"
    output_file = "arham_with_embeddings.json"
    
    # Check for OpenRouter API Key
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: OPENROUTER_API_KEY environment variable is not set.")
        print("Please export your API key first:")
        print('  export OPENROUTER_API_KEY="sk-or-..."')
        sys.exit(1)
        
    # Configure OpenAI Client for OpenRouter
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key
    )
    
    print(f"Loading data from {input_file}...")
    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Error: {input_file} not found.")
        return

    total_chunks = len(data)
    # Using text-embedding-3-small (OpenRouter will proxy this to OpenAI)
    # You can change this to other models supported by OpenRouter if needed
    model_name = "text-embedding-3-small" 
    
    print(f"Generating embeddings for {total_chunks} chunks using '{model_name}' via OpenRouter...")
    
    BATCH_SIZE = 100
    embedded_data = []
    
    for i in range(0, total_chunks, BATCH_SIZE):
        batch = data[i:i + BATCH_SIZE]
        texts = [item['text'] for item in batch]
        
        print(f"  Processing batch {i} to {min(i + BATCH_SIZE, total_chunks)}...")
        
        try:
            response = client.embeddings.create(
                input=texts,
                model=model_name
            )
            
            for j, embedding_obj in enumerate(response.data):
                item = batch[j]
                item['embedding'] = embedding_obj.embedding
                embedded_data.append(item)
                
        except Exception as e:
            print(f"Error generating embedding for batch starting at {i}: {e}")
            print("Check if your OpenRouter model supports embeddings or if you have credits.")
            sys.exit(1)

    print(f"Embedding complete. {len(embedded_data)} items processed.")
    print(f"Saving to {output_file}...")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(embedded_data, f, indent=4, ensure_ascii=False)
        
    print("Done!")

if __name__ == "__main__":
    embed_data()
