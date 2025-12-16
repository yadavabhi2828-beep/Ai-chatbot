
import sys
import os

# Add src to path
sys.path.append("/Users/yadavabhishek/Documents/01_Projects/AI_ML/ai chatbot/src")

from chatbot.rag_chatbot import RAGChatbot

def test_first_session_answer():
    print("Initializing Chatbot...")
    bot = RAGChatbot()
    
    query = "What happens in a first physiotherapy session?"
    print(f"\nQuery: {query}")
    
    # Simulate Retrieval (should get global context anyway, but let's see if it retrieves anything else)
    context = bot.retrieve_context(query)
    
    # Generate Answer
    answer = bot.generate_answer(query, context)
    
    print("-" * 50)
    print("ANSWER:")
    print(answer)
    print("-" * 50)
    
    # Verification checks
    required_keywords = ["Discussion", "Assessment", "Plan", "Treatment"]
    missing = [kw for kw in required_keywords if kw.lower() not in answer.lower()]
    
    if not missing:
        print("\nSUCCESS: Answer contains all expected steps.")
    else:
        print(f"\nWARNING: Answer might be missing steps: {missing}")

if __name__ == "__main__":
    test_first_session_answer()
