---
title: Stress Detection AI
emoji: 🧠
colorFrom: indigo
colorTo: green
sdk: docker
pinned: false
---

# Mental Health Stress Detection Project

This project implements an end-to-end Machine Learning model to detect stress from text data (social media posts).

## Project Structure
- `data/`: Contains the original and processed datasets.
- `models/`: Contains the trained Random Forest model and TF-IDF vectorizer.
- `src/`:
  - `preprocessing.py`: Script to clean and tokenize text.
  - `train.py`: Script to train the model on the processed data.
  - `predict.py`: Script for inference on new text samples.
- `app.py`: The Flask server for web deployment.
- `Dockerfile`: Configuration for Hugging Face Spaces.
- `requirements.txt`: Python dependencies.

## Installation
Ensure you have Python 3.10+ installed. Install the requirements using:
```bash
pip install -r requirements.txt
```

## How to Run Locally
To run the Flask web interface locally:
```bash
python app.py
```

## Model Performance
The model is trained on a balanced Twitter dataset and achieves approximately **83% accuracy** with balanced precision and recall for both stressed and non-stressed classes.
