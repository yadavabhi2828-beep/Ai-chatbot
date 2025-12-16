document.addEventListener('DOMContentLoaded', () => {
    const chatForm = document.getElementById('chat-form');
    const userInput = document.getElementById('user-input');
    const chatMessages = document.getElementById('chat-messages');
    const themeToggle = document.getElementById('theme-toggle');

    // Theme Handling
    let isDark = false;
    themeToggle.addEventListener('click', () => {
        isDark = !isDark;
        document.documentElement.setAttribute('data-theme', isDark ? 'dark' : 'light');
        themeToggle.textContent = isDark ? '☀️' : '🌙';
    });

    // Helper: Add Message to UI
    function addMessage(text, isUser = false) {
        const messageDiv = document.createElement('div');
        messageDiv.classList.add('message');
        messageDiv.classList.add(isUser ? 'user-message' : 'bot-message');

        const contentDiv = document.createElement('div');
        contentDiv.classList.add('message-content');
        
        // Simple Markdown-ish parsing for bold text
        if (!isUser) {
            text = text.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
            // Convert newlines to breaks
            text = text.replace(/\n/g, '<br>');
        }
        
        contentDiv.innerHTML = text;
        
        messageDiv.appendChild(contentDiv);
        chatMessages.appendChild(messageDiv);
        
        // Scroll to bottom
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    // Helper: Show/Hide Typing Indicator
    let typingIndicator = document.createElement('div');
    typingIndicator.classList.add('typing-indicator');
    typingIndicator.innerHTML = `
        <div class="dot"></div>
        <div class="dot"></div>
        <div class="dot"></div>
    `;
    
    function showTyping() {
        chatMessages.appendChild(typingIndicator);
        typingIndicator.style.display = 'flex';
        chatMessages.scrollTop = chatMessages.scrollHeight;
    }

    function hideTyping() {
        typingIndicator.style.display = 'none';
        if (typingIndicator.parentNode) {
            typingIndicator.parentNode.removeChild(typingIndicator);
        }
    }

    // Form Submit Handler
    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const message = userInput.value.trim();
        if (!message) return;

        // Add User Message
        addMessage(message, true);
        userInput.value = '';
        userInput.focus();

        // Show Typing Indicator
        showTyping();

        try {
            const response = await fetch('/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ message: message })
            });

            const data = await response.json();
            
            // Remove Typing Indicator
            hideTyping();

            // Add Bot Response
            if (response.ok) {
                addMessage(data.response);
            } else {
                addMessage("Sorry, I'm having trouble connecting to the server. Please try again.");
            }
        } catch (error) {
            hideTyping();
            addMessage("Network Error: Could not reach the chatbot server.");
            console.error('Error:', error);
        }
    });
});
