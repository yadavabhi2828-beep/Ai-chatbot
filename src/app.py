from flask import Flask, render_template, request, jsonify, Response, stream_with_context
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

    # STREAMING RESPONSE GENERATOR
    def generate():
        # 1. Advanced Safety Check with Sanitization
        is_safe, result = bot.sanitize_and_check_safety(user_input)
        
        if not is_safe:
            # Blocked - malicious query even after sanitization
            yield result
            return
        
        # If safe, result contains either original query or sanitized query
        actual_query = result

        # 1.5 FAQ Check (Manual Priority) - use sanitized query
        from chatbot.faqs import check_faq
        faq_response = check_faq(actual_query)
        if faq_response:
             yield faq_response
             return

        try:
            # 2. Retrieval - use sanitized query
            context = bot.retrieve_context(actual_query)
            
            # 3. Generation (Streaming) - use sanitized query
            # Note: We skip 'validate_output' for streaming because we can't regex check a partial stream easily.
            # We rely on the system prompt's "Bad Response" examples for safety here.
            for chunk in bot.generate_answer_stream(actual_query, context):
                yield chunk
                
        except Exception as e:
            print(f"Error processing request: {e}")
            yield "I encountered an internal error. Please try again."

    return Response(stream_with_context(generate()), mimetype='text/plain')

if __name__ == "__main__":
    app.run(debug=True, port=5001)
