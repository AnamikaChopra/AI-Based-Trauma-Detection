# 🤖 AI Based Trauma Detection

> An AI-powered medical diagnostic system that combines **Deep Learning** and **NLP** to detect physical and psychological trauma in real-time.


---

## 📌 Overview

**AI Based Trauma Detection** is an end-to-end machine learning system built to assist healthcare providers in diagnosing trauma faster and more accurately. It combines **Computer Vision (CNN)** for analyzing medical X-ray images and **NLP + Speech AI** for screening psychological conditions like depression, anxiety, and PTSD — all delivered through a real-time web application.

This project demonstrates practical, production-style implementation of AI across **vision, language, and audio modalities**, going beyond model training to include API design, system integration, and deployment.

---

## 🧠 AI/ML Highlights

| Capability | Technology Used |
|---|---|
| Image Classification | **CNN (MobileNetV2)** + Transfer Learning |
| Psychological Text Analysis | **NLP** (keyword + sentiment-based classification) |
| Speech-to-Text | **OpenAI Whisper** (ASR) |
| Voice Emotion Indicators | Audio feature extraction (pitch, energy, pauses) |
| Multi-Modal Fusion | Combined text + audio confidence scoring |

---

## ⚙️ How It Works

```
Medical Image  ──► Preprocessing ──► MobileNetV2 (CNN) ──► Trauma Classification
Patient Speech ──► Whisper (ASR)  ──► NLP Analysis        ──► Psychological Assessment
                                   ──► Voice Feature Extraction ──► Combined Score
```

1. **Physical Trauma Detection** – X-ray image is preprocessed and passed through a MobileNetV2 model fine-tuned via transfer learning to classify trauma severity.
2. **Psychological Assessment** – Patient speech is transcribed using OpenAI Whisper, then analyzed using an NLP pipeline (keyword scoring + sentiment analysis) to flag signs of depression, anxiety, or PTSD.
3. **Multi-Modal Scoring** – When both text and voice indicators align, the system raises confidence in its assessment.

---

## 🚀 Key Features

- 🩻 X-ray based physical trauma detection — **95.1% accuracy**
- 🧠 NLP-based psychological screening (Depression / Anxiety / PTSD / Stress)
- 🎤 Audio-to-text transcription using **OpenAI Whisper**
- 📊 Multi-modal assessment combining text + voice
- ⚡ Real-time inference — results in **~2.3 seconds**
- 💾 Patient record management with searchable history
- 🌐 Clean, responsive web interface (no installation needed for end users)

---

## 🛠️ Tech Stack

**AI / ML**
- TensorFlow / Keras — model training & inference
- MobileNetV2 — CNN backbone (Transfer Learning)
- OpenAI Whisper — speech recognition
- NumPy — numerical processing

**Backend**
- Python, Flask (REST API)
- Flask-CORS

**Frontend**
- HTML5, CSS3, JavaScript (Vanilla, no framework overhead)

**Data**
- JSON-based storage (designed for easy migration to PostgreSQL)

---

## 📊 Performance

| Metric | Result |
|---|---|
| Physical trauma detection accuracy | **95.1%** |
| AUC-ROC | 0.968 |
| Psychological assessment agreement | 78.3% |
| End-to-end inference latency | **2.3 seconds** |
| Model size | 11.2 MB (lightweight, CPU-deployable) |

---

## 📁 Project Structure

```
AI-Based-Trauma-Detection/
├── backend/
│   ├── app.py                  # Flask API server
│   ├── model/
│   │   └── cnn_model.h5        # Trained MobileNetV2 model
│   ├── psych_assessment.py     # NLP psychological analysis
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
└── README.md
```

---

## ⚡ Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/<AnamikaChopra>/AI-Based-Trauma-Detection.git
cd AI-Based-Trauma-Detection/backend

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the backend
python app.py

# 4. Open frontend/index.html in your browser
```

---

## 🎯 Why This Project Matters

This project was built to explore how AI can support — not replace — clinical decision-making in time-critical environments like emergency departments, where faster preliminary screening can directly improve patient outcomes. It reflects hands-on experience across the **full AI product lifecycle**: data preparation, model training, transfer learning, API development, and deployment-ready system design.

---

## 📜 License

This project was developed as part of a 4th Year B.Tech Major Project (Academic Use).

---

⭐ If you found this project interesting, consider giving it a star!
