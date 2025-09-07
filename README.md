# Face Emotion Detection

A real-time Facial Emotion Detection System using a YOLOv8 model (trained on FER2013), built with Python, OpenCV, and Deep Learning.
This project detects human emotions (such as Happy, Sad, Angry, Neutral, etc.) from webcam or input images, and displays live probabilities with a smooth UI.

## Features

Real-time webcam emotion detection
Displays probability scores for each detected emotion
Custom background for text overlays for better readability
Dockerized environment (no manual Python setup needed)
Easy to run with requirements.txt or Docker

## Project Structure
```bash

Face_Emotion_Detection/
│-- app.py                # Main application script
│-- model/                # Pre-trained YOLOv8 emotion recognition model
│-- requirements.txt      # Python dependencies
│-- Dockerfile            # Docker setup
│-- README.md             # Documentation (this file)
│-- images/               # Example output images
│-- videos/               # Example output videos

```
## Model Details


### Dataset

| Split   | Images | Classes        |
|---------|--------|----------------|
| **FER2013 (Facial Expression Recognition 2013)** | 35,887 | Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral |
| Train   | 28,709 | All 7 classes  |
| Test    | 7,178  | All 7 classes  |

---

### ⚙️ Training Configuration

| Parameter  | Value             |
| ---------- | ----------------- |
| Dataset    | FER2013           |
| Epochs     | 50                |
| Batch Size | 32                |
| Image Size | 48×48 (grayscale) |
| Optimizer  | Adam              |

---

###  Model Performance

| Metric             | Accuracy |
| ------------------ | -------- |
| **Top-1 Accuracy** | ~71%    |
| **Top-5 Accuracy** | ~99.4%    |
| **Loss (final)** | ~0.60    |

---

###  Interpretation

* **Top-1 Accuracy (71%)** → The model’s **first prediction** is correct \~65.5% of the time.
*  **Top-5 Accuracy (99.4%)** → The **true emotion** is within the top 5 predictions \~99.4% of the time.
  *(Since FER2013 has 7 total classes, this means the model almost always includes the correct label in its top guesses.)*


---

## Installation & Usage  

### 🔹 Option 1: Run Locally (with Python venv)  
1. Clone the repository:  
   ```bash
   git clone https://github.com/your-username/Face_Emotion_Detection.git
   cd Face_Emotion_Detection
   ````

2. Create & activate virtual environment:

   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On Linux/Mac
   source venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the application:

   ```bash
   python app.py
   ```

---

### 🔹 Option 2: Run with Docker 

1. Build the Docker image:

   ```bash
   docker build -t emotion-app .
   ```

2. Run the container:

   ```bash
   docker run -it --rm --device=/dev/video0 emotion-app
   ```

   >  Replace `/dev/video0` with your webcam device (Linux/Mac).
   > On **Windows/Mac Docker Desktop**, webcam passthrough requires extra setup.

---

## Example Outputs

* **Overlay of all emotions with probabilities**
<!-- sample images attach -->
<img src="/images/face_neutral.png" alt="neutral" width="400" height="400"/>
<img src="/images/face_happy.png" alt="happy" width="400" height="400"/>
<img src="/images/face_sad.png" alt="sad" width="400" height="400"/>
<img src="/images/face_surprise.png" alt="surprise" width="400" height="400"/>
<img src="/images/face_angry.png" alt="angry" width="400" height="400"/>
<img src="/images/face_disgust.png" alt="disgust" width="400" height="400"/>
<img src="/images/face_fear.png" alt="fear" width="400" height="400"/>



* **Live Webcam Feed** with emotion label & confidence score
```markdown
![Watch the demo video]([/videos/Emotion%20detection.mp4](https://github.com/Rimsha002/Face-Emotion-Detection/blob/main/videos/Emotion%20detection.mp4))
```

---

## Requirements

* Python 3.8+
* OpenCV
* PyTorch / TensorFlow (depending on model used)
* NumPy
* Gradio (optional, for web-based UI)

All dependencies are listed in `requirements.txt`.

---

## Contributing

If you'd like to improve emotion accuracy, try:

* Training on larger datasets
* Adding more emotion classes
* Improving real-time performance

---


## Author

Developed by **\[Rimsha002]** ✨


