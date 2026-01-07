"""
Supervised Learning Model untuk Chatbot Pencucian Seragam
Menggunakan Multinomial Naive Bayes Classifier

Preprocessing:
- Case folding (lowercase)
- Tokenization
- Punctuation removal
- Lemmatization
- TF-IDF Vectorization

Author: Lutfi
Universitas Pamulang - Data Mining
"""

import json
import pickle
import os
import nltk
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from nltk.stem import WordNetLemmatizer
import warnings

warnings.filterwarnings('ignore')

# Download NLTK resources jika belum ada
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/wordnet')
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    nltk.download('punkt_tab', quiet=True)

lemmatizer = WordNetLemmatizer()


def clean_text(text):
    """
    Membersihkan dan memproses teks:
    1. Lowercase (case folding)
    2. Hapus tanda baca (punctuation removal)
    3. Tokenisasi
    4. Lemmatisasi
    """
    text = text.lower()  # Case folding
    text = text.translate(str.maketrans('', '', string.punctuation))  # Remove punctuation
    tokens = nltk.word_tokenize(text)  # Tokenization
    tokens = [lemmatizer.lemmatize(word) for word in tokens]  # Lemmatization
    return " ".join(tokens)


def load_dataset(dataset_path='dataset.json'):
    """Load dataset dari file JSON"""
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def prepare_training_data(dataset):
    """
    Prepare data untuk training
    Returns: X (patterns), y (tags), intent_responses (mapping tag to response)
    """
    X = []  # Input patterns
    y = []  # Labels (tags)
    intent_responses = {}  # Mapping tag ke response
    
    for intent in dataset:
        tag = intent['tag']
        intent_responses[tag] = intent['responses']
        
        for pattern in intent['patterns']:
            X.append(pattern)
            y.append(tag)
    
    return X, y, intent_responses


def train_model(X, y, test_size=0.1, random_state=42):
    """
    Train Multinomial Naive Bayes model dengan TF-IDF features
    
    Args:
        X: List of input patterns
        y: List of labels (tags)
        test_size: Proporsi data untuk testing (default 10%)
        random_state: Random seed untuk reproducibility
    
    Returns:
        model: Trained Naive Bayes model
        vectorizer: TF-IDF vectorizer
        X_train, X_test, y_train, y_test: Split data
    """
    # Split data menjadi training dan testing (stratify jika memungkinkan)
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    except ValueError:
        # Jika stratify gagal (terlalu sedikit sampel), split tanpa stratify
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
    
    # TF-IDF Vectorization dengan preprocessing
    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        max_features=500,
        ngram_range=(1, 2)  # Unigram dan bigram
    )
    
    # Transform training data
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Train Multinomial Naive Bayes
    model = MultinomialNB(alpha=1.0)
    model.fit(X_train_tfidf, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("=" * 60)
    print("SUPERVISED LEARNING MODEL - MULTINOMIAL NAIVE BAYES")
    print("=" * 60)
    print(f"\n[*] Dataset Summary:")
    print(f"   Total Samples: {len(X)}")
    print(f"   Training Samples: {len(X_train)}")
    print(f"   Testing Samples: {len(X_test)}")
    print(f"   Number of Classes: {len(set(y))}")
    
    print(f"\n[OK] Model Training Complete!")
    print(f"   Accuracy on Test Set: {accuracy:.2%}")
    
    print(f"\n[*] Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
    
    return model, vectorizer, X_train, X_test, y_train, y_test


def save_model(model, vectorizer, intent_responses, model_dir='models'):
    """Save trained model, vectorizer, and intent responses"""
    os.makedirs(model_dir, exist_ok=True)
    
    # Save model
    with open(f'{model_dir}/naive_bayes_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    # Save vectorizer
    with open(f'{model_dir}/tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(vectorizer, f)
    
    # Save intent responses
    with open(f'{model_dir}/intent_responses.pkl', 'wb') as f:
        pickle.dump(intent_responses, f)
    
    print(f"\n[SAVE] Model saved to '{model_dir}/' directory")
    print(f"   - naive_bayes_model.pkl")
    print(f"   - tfidf_vectorizer.pkl")
    print(f"   - intent_responses.pkl")


def load_trained_model(model_dir='models'):
    """Load trained model, vectorizer, and intent responses"""
    with open(f'{model_dir}/naive_bayes_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    with open(f'{model_dir}/tfidf_vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    
    with open(f'{model_dir}/intent_responses.pkl', 'rb') as f:
        intent_responses = pickle.load(f)
    
    return model, vectorizer, intent_responses


def predict_intent(user_input, model, vectorizer):
    """
    Predict intent dari user input
    
    Returns:
        predicted_tag: Predicted intent tag
        confidence: Confidence score (probability)
    """
    # Transform input dengan vectorizer
    input_tfidf = vectorizer.transform([user_input])
    
    # Predict
    predicted_tag = model.predict(input_tfidf)[0]
    
    # Get confidence (probability)
    probabilities = model.predict_proba(input_tfidf)[0]
    confidence = max(probabilities)
    
    return predicted_tag, confidence


def get_response(user_input, model, vectorizer, intent_responses, confidence_threshold=0.3):
    """
    Get chatbot response based on predicted intent
    
    Args:
        user_input: User's question
        model: Trained Naive Bayes model
        vectorizer: TF-IDF vectorizer
        intent_responses: Mapping of tags to responses
        confidence_threshold: Minimum confidence to return response
    
    Returns:
        response: Chatbot response
        tag: Predicted intent tag
        confidence: Confidence score
    """
    predicted_tag, confidence = predict_intent(user_input, model, vectorizer)
    
    if confidence < confidence_threshold:
        response = "Maaf, saya tidak yakin dengan pertanyaan Anda. Bisa diulang dengan kalimat yang lebih jelas?"
    else:
        # Get response dari intent
        import random
        response = random.choice(intent_responses[predicted_tag])
    
    return response, predicted_tag, confidence


if __name__ == '__main__':
    print("\n[*] Training Chatbot Supervised Learning Model...")
    print("=" * 60)
    
    # Load dataset
    print("\n[*] Loading dataset...")
    dataset = load_dataset('dataset.json')
    print(f"   Loaded {len(dataset)} intents/categories")
    
    # Prepare training data
    print("\n[*] Preparing training data...")
    X, y, intent_responses = prepare_training_data(dataset)
    print(f"   Total patterns: {len(X)}")
    
    # Train model
    print("\n[*] Training model...")
    model, vectorizer, X_train, X_test, y_train, y_test = train_model(X, y)
    
    # Save model
    save_model(model, vectorizer, intent_responses)
    
    # Test dengan beberapa contoh
    print("\n" + "=" * 60)
    print("[*] TESTING MODEL")
    print("=" * 60)
    
    test_questions = [
        "Deterjen apa yang boleh digunakan?",
        "Berapa lama merendam seragam?",
        "Boleh pakai pewangi tidak?",
        "Bagaimana cara menjemur yang benar?"
    ]
    
    for question in test_questions:
        response, tag, confidence = get_response(question, model, vectorizer, intent_responses)
        print(f"\n[Q] {question}")
        print(f"   Tag: {tag} (Confidence: {confidence:.2%})")
        print(f"   [A] {response}")
    
    print("\n" + "=" * 60)
    print("[OK] Training Complete! Model is ready to use.")
    print("=" * 60)
