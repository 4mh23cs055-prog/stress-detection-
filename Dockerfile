# Use official Python image
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Download NLTK data (required for the model)
RUN python -c "import nltk; nltk.download('stopwords')"

# Expose port 5000 for Flask
EXPOSE 7860

# Command to run the app (HF Spaces uses 7860 by default)
CMD ["python", "app.py"]
