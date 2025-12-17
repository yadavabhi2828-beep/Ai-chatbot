import sys
import os
sys.path.append(os.path.abspath("src"))
from chatbot.rag_chatbot import RAGChatbot

print("Initializing Chatbot...")
bot = RAGChatbot()

q = "What treatments do you offer for knee pain?"
print(f"\nQuery: {q}")

print("--- Retrieval ---")
context = bot.retrieve_context(q, k=3)
for i, ctx in enumerate(context):
    meta = ctx['meta']
    print(f"Chunk {i+1}: {meta.get('title')} | Source: {meta.get('source')}")
    print(f"Content Start: {ctx['text'][:100]}...")
