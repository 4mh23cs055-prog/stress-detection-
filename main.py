import os
import sys
from src.preprocessing import load_and_preprocess
from src.train import train_model
from src.predict import predict_stress

def main():
    dataset_path = 'data/Twitter_Full.csv'
    processed_data_path = 'data/processed_data.csv'
    
    print("=== Mental Health Stress Detection Project ===")
    
    # 1. Preprocessing
    if not os.path.exists(processed_data_path):
        print("\nStep 1: Preprocessing data...")
        df = load_and_preprocess(dataset_path)
        df.to_csv(processed_data_path, index=False)
        print(f"Preprocessing complete. Saved to {processed_data_path}")
    else:
        print("\nStep 1: Processed data found. Skipping preprocessing.")

    # 2. Training
    if not os.path.exists('models/stress_model.pkl'):
        print("\nStep 2: Training model...")
        train_model(processed_data_path)
        print("Training complete.")
    else:
        print("\nStep 2: Model already exists. Skipping training.")

    # 3. Demonstration
    print("\nStep 3: Running prediction demonstration...")
    sample_texts = [
        "I had a great day today! I feel happy and relaxed.",
        "The workload is too much, I am losing my mind and I can't keep up with the stress."
    ]
    
    for text in sample_texts:
        prediction = predict_stress(text)
        print(f"\nText: {text}")
        print(f"Result: {prediction}")

    print("\nProject is ready! You can use 'src/predict.py' to test other inputs.")

if __name__ == "__main__":
    main()
