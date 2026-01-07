// ==========================================
// CONFIGURATION
// ==========================================
const API_URL = window.location.origin + '/api/chat';
const chatContainer = document.getElementById('chatContainer');
const userInput = document.getElementById('userInput');
const sendBtn = document.getElementById('sendBtn');
const exitBtn = document.getElementById('exitBtn');
const quickQuestions = document.querySelectorAll('.quick-btn');

// ==========================================
// UTILITY FUNCTIONS
// ==========================================
function getCurrentTime() {
    const now = new Date();
    return now.toLocaleTimeString('id-ID', { hour: '2-digit', minute: '2-digit' });
}

function scrollToBottom() {
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

function createMessageElement(text, isUser = false) {
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${isUser ? 'user-message' : 'bot-message'}`;
    
    messageDiv.innerHTML = `
        <div class="message-avatar">
            <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                ${isUser ? 
                    '<path d="M12 12c2.21 0 4-1.79 4-4s-1.79-4-4-4-4 1.79-4 4 1.79 4 4 4zm0 2c-2.67 0-8 1.34-8 4v2h16v-2c0-2.66-5.33-4-8-4z" fill="currentColor"/>' :
                    '<path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm0 18c-4.41 0-8-3.59-8-8s3.59-8 8-8 8 3.59 8 8-3.59 8-8 8z" fill="currentColor"/><circle cx="15.5" cy="9.5" r="1.5" fill="currentColor"/><circle cx="8.5" cy="9.5" r="1.5" fill="currentColor"/><path d="M12 17.5c2.33 0 4.31-1.46 5.11-3.5H6.89c.8 2.04 2.78 3.5 5.11 3.5z" fill="currentColor"/>'
                }
            </svg>
        </div>
        <div class="message-content">
            <div class="message-bubble">
                <p>${escapeHtml(text)}</p>
            </div>
            <span class="message-time">${getCurrentTime()}</span>
        </div>
    `;
    
    return messageDiv;
}

function createTypingIndicator() {
    const typingDiv = document.createElement('div');
    typingDiv.className = 'message bot-message';
    typingDiv.id = 'typingIndicator';
    
    typingDiv.innerHTML = `
        <div class="message-avatar">
            <svg viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
                <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm0 18c-4.41 0-8-3.59-8-8s3.59-8 8-8 8 3.59 8 8-3.59 8-8 8z" fill="currentColor"/>
                <circle cx="15.5" cy="9.5" r="1.5" fill="currentColor"/>
                <circle cx="8.5" cy="9.5" r="1.5" fill="currentColor"/>
                <path d="M12 17.5c2.33 0 4.31-1.46 5.11-3.5H6.89c.8 2.04 2.78 3.5 5.11 3.5z" fill="currentColor"/>
            </svg>
        </div>
        <div class="message-content">
            <div class="message-bubble">
                <div class="typing-indicator">
                    <span class="typing-dot"></span>
                    <span class="typing-dot"></span>
                    <span class="typing-dot"></span>
                </div>
            </div>
        </div>
    `;
    
    return typingDiv;
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// ==========================================
// CHAT FUNCTIONS
// ==========================================
async function sendMessage(message) {
    if (!message.trim()) return;
    
    // Add user message
    const userMessage = createMessageElement(message, true);
    chatContainer.appendChild(userMessage);
    scrollToBottom();
    
    // Clear input
    userInput.value = '';
    
    // Disable send button
    sendBtn.disabled = true;
    
    // Show typing indicator
    const typingIndicator = createTypingIndicator();
    chatContainer.appendChild(typingIndicator);
    scrollToBottom();
    
    try {
        // Send request to API
        const response = await fetch(API_URL, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ message: message })
        });
        
        if (!response.ok) {
            throw new Error('Network response was not ok');
        }
        
        const data = await response.json();
        
        // Remove typing indicator
        typingIndicator.remove();
        
        // Add bot response
        const botMessage = createMessageElement(data.response, false);
        chatContainer.appendChild(botMessage);
        scrollToBottom();
        
    } catch (error) {
        console.error('Error:', error);
        
        // Remove typing indicator
        typingIndicator.remove();
        
        // Show error message
        const errorMessage = createMessageElement(
            'Maaf, terjadi kesalahan. Silakan coba lagi.',
            false
        );
        chatContainer.appendChild(errorMessage);
        scrollToBottom();
    } finally {
        // Re-enable send button
        sendBtn.disabled = false;
        userInput.focus();
    }
}

// ==========================================
// EVENT LISTENERS
// ==========================================
sendBtn.addEventListener('click', () => {
    const message = userInput.value.trim();
    if (message) {
        sendMessage(message);
    }
});

userInput.addEventListener('keypress', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        const message = userInput.value.trim();
        if (message) {
            sendMessage(message);
        }
    }
});

// Quick question buttons
quickQuestions.forEach(btn => {
    btn.addEventListener('click', () => {
        const question = btn.getAttribute('data-question');
        userInput.value = question;
        sendMessage(question);
    });
});

// Auto-focus input on load
window.addEventListener('load', () => {
    userInput.focus();
});

// Exit button
if (exitBtn) {
    exitBtn.addEventListener('click', () => {
        const confirmed = confirm('Apakah Anda yakin ingin keluar dari chatbot? \n\nSemua histori percakapan akan hilang.');
        if (confirmed) {
            // Close the window or redirect to a thank you page
            const thankYou = confirm('Terima kasih telah menggunakan Chatbot Pencucian Seragam!\n\nKlik OK untuk menutup tab ini atau Cancel untuk kembali.');
            if (thankYou) {
                window.close();
                // If window.close() doesn't work (not opened by script), redirect
                setTimeout(() => {
                    window.location.href = 'about:blank';
                }, 100);
            }
        }
    });
}

// ==========================================
// INITIALIZE
// ==========================================
console.log('Chatbot initialized successfully!');
