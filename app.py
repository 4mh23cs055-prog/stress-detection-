from flask import Flask, request, render_template, jsonify
import joblib
import os
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

app = Flask(__name__)

# Load model and vectorizer
MODEL_PATH = 'models/stress_model.pkl'
VECTORIZER_PATH = 'models/tfidf_vectorizer.pkl'

# Ensure NLTK data is downloaded
nltk.download('stopwords')

# Load the trained model and vectorizer
try:
    model = joblib.load(MODEL_PATH)
    tfidf = joblib.load(VECTORIZER_PATH)
except FileNotFoundError:
    print("Error: Model files not found. Please run main.py first to train the model.")
    exit(1)

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Lowercase
    text = text.lower()
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    # Tokenize and remove stopwords
    stop_words = set(stopwords.words('english'))
    stemmer = PorterStemmer()
    
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    
    return " ".join(words)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        user_input = request.form['text']
        if not user_input:
            return render_template('index.html', prediction="Please enter some text.")
        
        # Preprocess and predict
        cleaned_input = clean_text(user_input)
        vectorized_input = tfidf.transform([cleaned_input])
        prediction = model.predict(vectorized_input)
        
        result = "Stressed" if prediction[0] == 1 else "Not Stressed"
        
        return render_template('index.html', 
                             prediction=result, 
                             original_text=user_input,
                             is_stressed=(prediction[0] == 1))

if __name__ == '__main__':
    # Hugging Face Spaces uses port 7860
    port = int(os.environ.get("PORT", 7860))
    print(f"Starting Flask server on http://0.0.0.0:{port}")
    app.run(host='0.0.0.0', port=port)
