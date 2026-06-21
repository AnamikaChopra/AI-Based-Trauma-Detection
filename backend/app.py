"""
TraumaSense AI - Backend with Audio Support
Whisper (Speech-to-Text) + DistilBERT (NLP Analysis)
"""

import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import json
import traceback
from datetime import datetime

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
DATA_FILE = 'patient_data.json'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ── Load CNN Model ─────────────────────────────────────────────
cnn_model = None
try:
    import tensorflow as tf
    cnn_model = tf.keras.models.load_model("model/cnn_model.h5", compile=False)
    cnn_model.compile(optimizer='adam', loss='binary_crossentropy')
    print("✅ CNN Model Loaded Successfully")
except Exception as e:
    print(f"⚠️ CNN Model not loaded: {e}")

# ── Load Whisper ───────────────────────────────────────────────
whisper_model = None
try:
    import whisper
    whisper_model = whisper.load_model("base")
    print("✅ Whisper Model Loaded Successfully")
except Exception as e:
    print(f"⚠️ Whisper not loaded: {e}")

# ── Load DistilBERT ────────────────────────────────────────────
nlp_pipeline = None
try:
    from transformers import pipeline
    nlp_pipeline = pipeline(
        "text-classification",
        model="bhadresh-savani/distilbert-base-uncased-emotion",
        top_k=None
    )
    print("✅ DistilBERT Emotion Model Loaded Successfully")
except Exception as e:
    print(f"⚠️ DistilBERT not loaded: {e}")

# ── Emotion → Clinical Mapping ─────────────────────────────────
EMOTION_MAP = {
    'sadness':  ('Depression',           'High',     'Immediate counselling and therapy recommended'),
    'fear':     ('Anxiety / PTSD',       'High',     'Trauma-focused CBT recommended'),
    'anger':    ('PTSD / Mood Disorder', 'Moderate', 'Anger management and therapy recommended'),
    'disgust':  ('Trauma Response',      'Moderate', 'Psychological evaluation recommended'),
    'joy':      ('No Concern',           'Low',      'No immediate action needed'),
    'surprise': ('Acute Stress',         'Low',      'Monitoring and support recommended'),
    'neutral':  ('Adjustment Disorder',  'Low',      'Routine check-up recommended'),
}

def classify_with_distilbert(text):
    if not nlp_pipeline:
        return keyword_fallback(text)
    results = nlp_pipeline(text[:512])[0]
    top = max(results, key=lambda x: x['score'])
    emotion = top['label'].lower()
    conf_pct = f"{top['score']*100:.1f}%"
    condition, severity, recommendation = EMOTION_MAP.get(
        emotion, ('Adjustment Disorder', 'Low', 'Routine check-up recommended')
    )
    return {
        'condition': condition,
        'severity': severity,
        'confidence': conf_pct,
        'recommendation': recommendation,
        'detected_emotion': emotion.title(),
        'all_emotions': {r['label']: f"{r['score']*100:.1f}%" for r in results}
    }

def keyword_fallback(text):
    t = text.lower()
    if any(w in t for w in ['depressed', 'sad', 'hopeless', 'worthless']):
        cond, sev = 'Depression', 'High'
    elif any(w in t for w in ['anxious', 'worried', 'panic', 'nervous', 'fear']):
        cond, sev = 'Anxiety', 'Moderate'
    elif any(w in t for w in ['trauma', 'flashback', 'nightmare', 'ptsd']):
        cond, sev = 'PTSD', 'High'
    elif any(w in t for w in ['angry', 'rage', 'furious']):
        cond, sev = 'PTSD / Mood Disorder', 'Moderate'
    else:
        cond, sev = 'Adjustment Disorder', 'Low'
    return {
        'condition': cond, 'severity': sev,
        'confidence': '75%',
        'recommendation': 'Mental health consultation recommended',
        'detected_emotion': 'N/A (keyword mode)',
        'all_emotions': {}
    }

def load_data():
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, 'r') as f:
            return json.load(f)
    return {'physical': [], 'psychological': []}

def save_data(data):
    with open(DATA_FILE, 'w') as f:
        json.dump(data, f, indent=2)

# ── Routes ─────────────────────────────────────────────────────
@app.route("/")
def home():
    return "<h1>TraumaSense AI Backend is Running!</h1>"

@app.route("/api/health")
def health():
    return jsonify({
        'status': 'online',
        'cnn_model': 'loaded' if cnn_model else 'simulation',
        'whisper': 'loaded' if whisper_model else 'not loaded',
        'distilbert': 'loaded' if nlp_pipeline else 'keyword fallback',
    })

@app.route("/api/analyze/physical", methods=["POST"])
def analyze_physical():
    try:
        if not cnn_model:
            return jsonify({
                'success': True,
                'injury': 'Mild Trauma Detected',
                'severity': 'Moderate',
                'confidence': '78.5%',
                'recommendation': 'Medical consultation recommended',
                'note': 'Simulated result'
            })
        file = request.files['image']
        filepath = os.path.join(UPLOAD_FOLDER, f"img_{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg")
        file.save(filepath)
        img = Image.open(filepath).convert("RGB").resize((128, 128))
        img_array = np.expand_dims(np.array(img) / 255.0, axis=0)
        pred = cnn_model.predict(img_array, verbose=0)[0][0]
        if pred < 0.45:
            result = {'injury': 'Normal', 'severity': 'Low', 'confidence': f'{(1-pred)*100:.1f}%', 'recommendation': 'No immediate action needed'}
        elif pred < 0.75:
            result = {'injury': 'Mild Trauma', 'severity': 'Moderate', 'confidence': f'{pred*100:.1f}%', 'recommendation': 'Medical consultation recommended'}
        else:
            result = {'injury': 'Severe Trauma', 'severity': 'High', 'confidence': f'{pred*100:.1f}%', 'recommendation': 'Immediate medical attention required'}
        return jsonify({'success': True, **result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route("/api/analyze/psychological", methods=["POST"])
def analyze_psych():
    try:
        text = request.json.get('text', '')
        if not text.strip():
            return jsonify({'error': 'No text provided'}), 400
        result = classify_with_distilbert(text)
        return jsonify({'success': True, **result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ── FIXED Audio Route ──────────────────────────────────────────
@app.route("/api/analyze/audio", methods=["POST"])
def analyze_audio():
    filepath = None
    try:
        print("\n--- Audio Analysis Request ---")

        if 'audio' not in request.files:
            print("ERROR: No audio field in request")
            return jsonify({'error': 'No audio file received. Make sure file field is named audio.'}), 400

        audio_file = request.files['audio']
        print(f"File received: {audio_file.filename}, content type: {audio_file.content_type}")

        if not audio_file or audio_file.filename == '':
            return jsonify({'error': 'Audio file is empty'}), 400

        # Always save as .wav for Whisper compatibility
        filename = f"audio_{datetime.now().strftime('%Y%m%d%H%M%S%f')}.wav"
        filepath = os.path.join(UPLOAD_FOLDER, filename)
        audio_file.save(filepath)

        file_size = os.path.getsize(filepath)
        print(f"Saved to: {filepath} | Size: {file_size} bytes")

        if file_size < 500:
            return jsonify({'error': 'Audio file too small or empty. Please use a valid .wav file.'}), 400

        if not whisper_model:
            return jsonify({'error': 'Whisper not loaded. Please restart backend.'}), 500

        # Transcribe
        print("Starting Whisper transcription...")
        result = whisper_model.transcribe(
            filepath,
            fp16=False,      # Must be False on CPU / Windows
            language='en',   # Force English for speed
            verbose=False
        )

        transcribed_text = result.get('text', '').strip()
        language = result.get('language', 'en')
        print(f"Transcription result: '{transcribed_text}'")

        if not transcribed_text:
            return jsonify({'error': 'Audio was silent or unclear. Please use one of the provided .wav files.'}), 400

        # Analyse with DistilBERT
        analysis = classify_with_distilbert(transcribed_text)
        print(f"Analysis: {analysis['condition']} - {analysis['severity']}")

        return jsonify({
            'success': True,
            'transcribed_text': transcribed_text,
            'language': language,
            **analysis
        })

    except Exception as e:
        print(f"AUDIO ERROR: {str(e)}")
        traceback.print_exc()
        return jsonify({'error': f'{str(e)}'}), 500

@app.route("/api/patient/save", methods=["POST"])
def save_patient():
    try:
        data = request.json
        all_data = load_data()
        all_data[data['type']].append(data)
        save_data(all_data)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route("/api/patient/search/<pid>/<ptype>")
def search_patient(pid, ptype):
    try:
        all_data = load_data()
        records = [r for r in all_data.get(ptype, []) if r.get('patientId') == pid]
        return jsonify({'success': True, 'records': records})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == "__main__":
    print("\n" + "="*60)
    print("🚀 TraumaSense AI Backend - WITH AUDIO SUPPORT")
    print("="*60)
    print(f"CNN Model  : {'✅ Loaded' if cnn_model    else '⚠️  Simulation mode'}")
    print(f"Whisper    : {'✅ Loaded' if whisper_model else '⚠️  Not loaded'}")
    print(f"DistilBERT : {'✅ Loaded' if nlp_pipeline  else '⚠️  Keyword fallback'}")
    print(f"Server     : http://localhost:5000")
    print("="*60 + "\n")
    app.run(debug=True, port=5000)