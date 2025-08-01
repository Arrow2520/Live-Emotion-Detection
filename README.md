# Live Emotion Detection Using CNN

This project performs real-time emotion detection from webcam feed using a custom-trained CNN on a modified FER-2013 dataset (excluding `Fear` and `Disgust` classes). 
It uses **OpenCV**, **MediaPipe**, and **TensorFlow/Keras** for efficient face tracking and emotion classification.

---

## Project Structure

Live-Emotion-Detection/
├── Dataset/
│ ├── FER2013
│ └── README.md
├── Model/
│ ├── EmotionModel.ipynb # Notebook for training the CNN
│ └── emotion_detection_model.h5 # Trained CNN model
├── FaceTrackingModule.py # MediaPipe face detection module
├── EmotionDetection.py # Live webcam emotion detection
├── requirements.txt # Python dependencies
└── README.md # This file


---

## Classes Used

| Class ID | Emotion   |
|----------|-----------|
| 0        | Angry     |
| 1        | Happy     |
| 2        | Neutral   |
| 3        | Sad       |
| 4        | Surprise  |

> **Note**: `Fear` and `Disgust` were removed due to poor model performance and high confusion.

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/yourusername/Live-Emotion-Detection.git
cd Live-Emotion-Detection
```

###  2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Add the FER2013 Dataset
Place your filtered FER2013 dataset inside the Dataset/FER2013/ folder.

### 4. Run emotion detection
```bash
python EmotionDetection.py
```

### Acknowledgements
- FER2013 Dataset (Original Dataset) : https://www.kaggle.com/datasets/msambare/fer2013
- TensorFlow / Keras
- MediaPipe by Google
- OpenCV


# FER2013 Dataset (Filtered)

This folder is intended to hold the FER2013 dataset with the following modifications:

- `Fear` and `Disgust` classes have been removed
- Remaining classes: `Angry`, `Happy`, `Neutral`, `Sad`, `Surprise`
- Format: Image folder structure compatible with `ImageDataGenerator.flow_from_directory()`

**Due to dataset size and licensing, the dataset is not included.**

You can download the original dataset from:
https://www.kaggle.com/datasets/msambare/fer2013

Then preprocess it accordingly to match this structure:
FER2013/
├── train/
│ ├── Angry/
│ ├── Happy/
│ ├── Neutral/
│ ├── Sad/
│ └── Surprise/
├── test/
│ ├── Angry/
│ ├── Happy/
│ ├── Neutral/
│ ├── Sad/
│ └── Surprise/