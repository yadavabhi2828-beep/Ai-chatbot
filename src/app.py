from flask import Flask, render_template, request, jsonify
import sys
import os

# Add src to path so we can import chatbot modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from chatbot.rag_chatbot import RAGChatbot, safety_router, validate_output

app = Flask(__name__)

# Initialize Chatbot
# We initialize it globally so it loads the DB once on startup
print("Initializing Chatbot...")
try:
    bot = RAGChatbot()
    print("Chatbot Ready.")
except Exception as e:
    print(f"Failed to initialize chatbot: {e}")
    bot = None

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    if not bot:
        return jsonify({"response": "System Error: Chatbot not initialized. Please check server logs."}), 500

    data = request.get_json()
    user_input = data.get("message", "")
    
    if not user_input.strip():
        return jsonify({"response": "Please enter a message."})

    # 1. Safety Check
    is_safe, refusal_msg = safety_router(user_input)
    if not is_safe:
        return jsonify({"response": refusal_msg})

    try:
        # 2. Retrieval
        context = bot.retrieve_context(user_input)
        
        # 3. Generation
        answer = bot.generate_answer(user_input, context)
        
        # 4. Output Validation
        is_valid, final_answer = validate_output(answer)
        
        return jsonify({"response": final_answer})
    except Exception as e:
        print(f"Error processing request: {e}")
        return jsonify({"response": "I encountered an internal error. Please try again."}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5001)
