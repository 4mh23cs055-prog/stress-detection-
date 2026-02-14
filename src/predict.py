import joblib
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    stop_words = set(stopwords.words('english'))
    stemmer = PorterStemmer()
    words = text.split()
    words = [stemmer.stem(w) for w in words if w not in stop_words]
    return " ".join(words)

model = None
tfidf = None

def predict_stress(text):
    global model, tfidf
    if model is None or tfidf is None:
        model = joblib.load('models/stress_model.pkl')
        tfidf = joblib.load('models/tfidf_vectorizer.pkl')
    
    cleaned_input = clean_text(text)
    vectorized_input = tfidf.transform([cleaned_input])
    prediction = model.predict(vectorized_input)
    
    return "Stressed" if prediction[0] == 1 else "Not Stressed"

if __name__ == "__main__":
    test_text = "I feel so overwhelmed with work and I can't sleep anymore. Everything is falling apart."
    result = predict_stress(test_text)
    print(f"Input: {test_text}")
    print(f"Prediction: {result}")
