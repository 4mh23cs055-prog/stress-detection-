import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download stopwords
nltk.download('stopwords')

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

def load_and_preprocess(file_path):
    # The dataset uses ';' as a separator
    df = pd.read_csv(file_path, sep=';')
    
    # Map columns based on file name or generic check
    if 'Twitter' in file_path:
        text_col = 'text'
        label_col = 'labels'
    else:
        text_col = 'Body_Title'
        label_col = 'label'
        
    # Drop rows with missing values in important columns
    df = df.dropna(subset=[text_col, label_col])
    
    # Convert labels to int
    df[label_col] = df[label_col].astype(int)
    
    print(f"Preprocessing text data from {file_path}...")
    df['cleaned_text'] = df[text_col].apply(clean_text)
    
    return df[['cleaned_text', label_col]].rename(columns={label_col: 'label'})

if __name__ == "__main__":
    # Use Twitter_Full.csv for a more balanced model
    df = load_and_preprocess('data/Twitter_Full.csv')
    print("Label distribution:\n", df['label'].value_counts())
    df.to_csv('data/processed_data.csv', index=False)
    print("Preprocessed data saved to data/processed_data.csv")
