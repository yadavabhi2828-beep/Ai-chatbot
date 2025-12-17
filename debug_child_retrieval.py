import sys
import os
sys.path.append(os.path.abspath("src"))
from chatbot.rag_chatbot import RAGChatbot

print("Initializing Chatbot...")
bot = RAGChatbot()

q = "Is physiotherapy suitable for children?"
print(f"\nQuery: {q}")

print("--- Retrieval (k=5) ---")
# Retrieve more than k=2 to see where the static chunk is hiding
context = bot.retrieve_context(q, k=5) 
for i, ctx in enumerate(context):
    meta = ctx['meta']
    print(f"Chunk {i+1}: {meta.get('title')} | Source: {meta.get('source')}")
    print(f"Content Start: {ctx['text'][:100]}...")
