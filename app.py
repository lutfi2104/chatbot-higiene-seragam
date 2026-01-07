from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import json

app = Flask(__name__, static_folder='static')
CORS(app)

# ==========================================
# LOAD SUPERVISED MODEL
# ==========================================
print("\n[INIT] Loading supervised learning model...")
try:
    from supervised_model import load_trained_model, predict_intent, get_response, clean_text
    model, vectorizer, intent_responses = load_trained_model('models')
    USE_SUPERVISED = True
    print("[OK] Supervised model loaded successfully!")
except Exception as e:
    print(f"[WARNING] Could not load supervised model: {e}")
    print("[INFO] Falling back to basic TF-IDF similarity")
    USE_SUPERVISED = False
    
    # Fallback to old implementation
    import nltk
    import string
    import warnings
    from nltk.stem import WordNetLemmatizer
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    
    warnings.filterwarnings('ignore')
    
    data_aturan = """
Air bersih yang digunakan adalah air PAM atau air sumur yang tidak berbau dan tidak berwarna bening.
Deterjen yang digunakan adalah deterjen rumah tangga biasa.
Dilarang menggunakan pewangi pelembut pelican atau parfum saat mencuci seragam.
Gunakan wadah terpisah seperti ember atau baskom untuk mencuci seragam.
Seragam tidak boleh dicampur dengan pakaian luar atau pakaian kotor lainnya saat dicuci.
Gunakan jemuran bersih dan hindari menjemur di lantai tanah atau tempat berdebu.
Pisahkan seragam kotor dari pakaian lain sejak di rumah.
Rendam seragam dalam air bersih dan deterjen selama 15 sampai 30 menit.
Gosok dengan tangan pada bagian yang kotor seperti kerah lengan dan dada.
Bilas seragam hingga tidak ada sisa sabun.
Peras air berlebih lalu jemur di tempat terbuka dan terkena sinar matahari langsung.
Sinar UV alami membantu mengurangi mikroba pada seragam.
Setelah kering sempurna dilipat rapi dan disimpan dalam kantong plastik bersih kering atau tas khusus pakaian.
Tidak diwajibkan menggunakan air panas atau disinfektan untuk mencuci seragam.
Tidak diperkenankan menggunakan pewangi pelembut dan pelicin pada saat pencucian.
Tidak disarankan untuk menyetrika seragam.
Fokus pada kebersihan fisik yaitu tidak ada noda bau dan debu serta pengeringan penuh.
Seragam harus disimpan terpisah dari pakaian pribadi saat dibawa ke pabrik.
Gunakan plastik atau tas khusus yang bersih dan tidak berbau dan noda untuk membawa seragam.
Seragam tidak boleh dibawa dalam keadaan lembab atau basah.
Pastikan seragam tidak ada noda bau atau kelembapan saat dibawa ke pabrik.
Pastikan seragam tidak ada rambut serpihan atau benda asing yang menempel.
Seragam harus dalam kondisi utuh tidak sobek dan kancing tidak lepas.
"""
    
    try:
        nltk.data.find('tokenizers/punkt')
        nltk.data.find('corpora/wordnet')
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        nltk.download('punkt', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)
        nltk.download('punkt_tab', quiet=True)
    
    kalimat_tokens = nltk.sent_tokenize(data_aturan)
    lemmatizer = WordNetLemmatizer()
    
    def clean_text(text):
        text = text.lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        tokens = nltk.word_tokenize(text)
        tokens = [lemmatizer.lemmatize(word) for word in tokens]
        return " ".join(tokens)
    
    def get_response_fallback(user_input):
        kalimat_tokens.append(user_input)
        TfidfVec = TfidfVectorizer(preprocessor=clean_text)
        tfidf_matrix = TfidfVec.fit_transform(kalimat_tokens)
        vals = cosine_similarity(tfidf_matrix[-1], tfidf_matrix)
        idx = vals.argsort()[0][-2]
        flat = vals.flatten()
        flat.sort()
        req_tfidf = flat[-2]
        
        if req_tfidf == 0:
            response = "Maaf, saya tidak menemukan informasi terkait hal tersebut dalam panduan pencucian seragam."
        else:
            response = kalimat_tokens[idx]
        
        kalimat_tokens.remove(user_input)
        return response

# ==========================================
# ROUTES
# ==========================================
@app.route('/')
def index():
    """Serve the main HTML page"""
    return send_from_directory('static', 'index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    """API endpoint for chatbot - uses supervised Naive Bayes model"""
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        
        if not user_message:
            return jsonify({'error': 'Message is required'}), 400
        
        # Check for greetings and thanks
        user_message_lower = user_message.lower()
        if user_message_lower in ['halo', 'hi', 'selamat pagi', 'pagi', 'siang', 'sore', 'hai']:
            bot_response = "Halo! Saya asisten panduan pencucian seragam produksi. Ada yang bisa saya bantu?"
            return jsonify({
                'response': bot_response,
                'status': 'success',
                'model': 'rule-based'
            })
        elif user_message_lower in ['terima kasih', 'makasih', 'thanks', 'thank you']:
            bot_response = "Sama-sama! Senang bisa membantu. 😊"
            return jsonify({
                'response': bot_response,
                'status': 'success',
                'model': 'rule-based'
            })
        
        # Use supervised model if available
        if USE_SUPERVISED:
            try:
                bot_response, predicted_tag, confidence = get_response(
                    user_message, model, vectorizer, intent_responses, confidence_threshold=0.05
                )
                return jsonify({
                    'response': bot_response,
                    'status': 'success',
                    'model': 'supervised',
                    'intent': predicted_tag,
                    'confidence': f"{confidence:.2%}"
                })
            except Exception as e:
                print(f"[ERROR] Supervised model error: {e}")
                # Fall through to fallback
        
        # Fallback to basic TF-IDF similarity
        bot_response = get_response_fallback(user_message)
        return jsonify({
            'response': bot_response,
            'status': 'success',
            'model': 'tfidf-fallback'
        })
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy', 'service': 'Chatbot Pencucian Seragam'})

@app.route('/accuracy')
def accuracy_dashboard():
    """Serve accuracy dashboard page"""
    return send_from_directory('static', 'accuracy.html')

@app.route('/results/<path:filename>')
def serve_results(filename):
    """Serve files from results directory (images, JSON, etc)"""
    return send_from_directory('results', filename)

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    """API endpoint to get accuracy metrics"""
    try:
        # Load evaluation results if exists
        if os.path.exists('results/evaluation_results.json'):
            with open('results/evaluation_results.json', 'r', encoding='utf-8') as f:
                results = json.load(f)
            return jsonify(results)
        else:
            return jsonify({
                'error': 'Evaluation results not found. Please run evaluate_accuracy.py first.'
            }), 404
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Railway uses PORT env var, local uses 2110
    port = int(os.environ.get('PORT', 2110))
    
    # For Railway: host must be 0.0.0.0, for local: also works fine
    app.run(host='0.0.0.0', port=port, debug=False)  # debug=False for production
    
    print(f"\n[INFO] Server running on port {port}")
    print(f"[INFO] Access chatbot: http://localhost:{port}")
    print(f"[INFO] Access accuracy dashboard: http://localhost:{port}/accuracy")
