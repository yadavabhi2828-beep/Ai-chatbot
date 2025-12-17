import sys
import os
sys.path.append(os.path.abspath("src"))
from chatbot.rag_chatbot import RAGChatbot

bot = RAGChatbot()
query = "What treatments do you offer for knee pain?"
print(f"Query: {query}")

context_items = bot.retrieve_context(query)
print(f"\n--- Retrieved {len(context_items)} Chunks ---")
found_services_list = False
for i, item in enumerate(context_items):
    title = item['meta'].get('title')
    print(f"\n[Chunk {i+1}] Source: {item['meta']['source']} | Title: {title}")
    if title == "All Services List":
        found_services_list = True

if found_services_list:
    print("\nFAIL: 'All Services List' was retrieved!")
else:
    print("\nSUCCESS: 'All Services List' was NOT retrieved (Specific Injection Logic Works).")
