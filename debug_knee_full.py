import sys
import os
sys.path.append(os.path.abspath("src"))
from chatbot.rag_chatbot import RAGChatbot

bot = RAGChatbot()
query = "What treatments do you offer for knee pain?"
print(f"Query: {query}")

context_items = bot.retrieve_context(query)
print(f"\n--- Retrieved {len(context_items)} Chunks ---")
for i, item in enumerate(context_items):
    print(f"\n[Chunk {i+1}] Source: {item['meta']['source']} | Title: {item['meta'].get('title')}")
    print(f"Text Preview: {item['text'][:150]}...")

print("\n--- Generating Answer ---")
ans = bot.generate_answer(query, context_items)
print(f"\n[Final Answer]:\n{ans}")
