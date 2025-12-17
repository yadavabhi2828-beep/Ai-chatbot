import sys
import os
sys.path.append(os.path.abspath("src"))
from chatbot.rag_chatbot import RAGChatbot

print("Initializing Chatbot...")
bot = RAGChatbot()

q = "Is physiotherapy suitable for children?"
print(f"\nQuery: {q}")

print("--- Retrieval (k=2) ---")
context = bot.retrieve_context(q, k=2)
for i, ctx in enumerate(context):
    meta = ctx['meta']
    print(f"Chunk {i+1}: {meta.get('title')}")
    print(f"Content Start: {ctx['text'][:100]}...")

print("\n--- Generation ---")
ans = bot.generate_answer(q, context)
print(ans)
