# Use official Python image
FROM python:3.10.11-slim

# Set working directory inside container
WORKDIR /app

# Copy dependency file
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Expose port (for Gradio or Flask apps)
# EXPOSE 7860

# Run the app
CMD ["python", "Emotion.py"]
