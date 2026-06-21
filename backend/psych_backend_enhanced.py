"""
TraumaSense AI - Enhanced Psychological Assessment Backend
Integrates:
1. Advanced text-based analysis
2. Audio-based voice analysis  
3. Synthetic data generation
"""

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import numpy as np
import json
from datetime import datetime
import os

# Import our psychological assessment modules
from psych_assessment_complete import (
    AdvancedTextPsychAssessment,
    AudioPsychAssessment,
    SyntheticDataGenerator
)

app = Flask(__name__)
CORS(app)

# Initialize assessment modules
text_analyzer = AdvancedTextPsychAssessment()
audio_analyzer = AudioPsychAssessment()
data_generator = SyntheticDataGenerator()

# Configuration
DATA_DIR = 'psych_data'
os.makedirs(DATA_DIR, exist_ok=True)

@app.route('/')
def home():
    return """
    <html>
    <head><title>TraumaSense AI - Psychological Assessment</title></head>
    <body style='font-family: Arial; padding: 40px; background: #f0f8ff;'>
        <h1 style='color: #0A4D8C;'>🧠 TraumaSense AI - Psychological Assessment Module</h1>
        <h2 style='color: #00A896;'>✅ Enhanced Backend Running!</h2>
        <h3>Available Endpoints:</h3>
        <ul>
            <li><strong>POST /api/analyze/psychological/text</strong> - Advanced text analysis</li>
            <li><strong>POST /api/analyze/psychological/audio</strong> - Audio voice analysis</li>
            <li><strong>POST /api/analyze/psychological/combined</strong> - Multi-modal analysis</li>
            <li><strong>GET /api/generate/synthetic-data</strong> - Generate training data</li>
            <li><strong>GET /api/generate/test-samples</strong> - Get test samples</li>
        </ul>
        <hr>
        <h3>Features:</h3>
        <ul>
            <li>✅ Enhanced NLP with sentiment analysis</li>
            <li>✅ Voice prosody and emotion detection</li>
            <li>✅ Crisis marker detection</li>
            <li>✅ Synthetic data generation</li>
            <li>✅ Multi-modal assessment integration</li>
        </ul>
    </body>
    </html>
    """

@app.route('/api/analyze/psychological/text', methods=['POST'])
def analyze_text():
    """
    Enhanced text-based psychological assessment
    
    Request JSON:
    {
        "text": "patient description or interview transcript"
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'No text provided'}), 400
        
        text = data.get('text', '').strip()
        
        if not text or len(text) < 10:
            return jsonify({
                'error': 'Text too short for analysis',
                'min_length': 10
            }), 400
        
        print(f"\n📝 Analyzing text: {text[:50]}...")
        
        # Perform advanced text analysis
        result = text_analyzer.analyze_text(text)
        
        print(f"   ✅ Result: {result['primary_condition']} ({result['severity']})")
        
        return jsonify(result)
        
    except Exception as e:
        print(f"❌ Error in text analysis: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/analyze/psychological/audio', methods=['POST'])
def analyze_audio():
    """
    Audio-based voice analysis
    
    Request JSON:
    {
        "audio_features": {
            "speech_rate": float,
            "pitch_mean": float,
            "pitch_variance": float,
            "energy_mean": float,
            "pause_ratio": float,
            "voice_tremor": float
        }
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'audio_features' not in data:
            return jsonify({'error': 'No audio features provided'}), 400
        
        audio_features = data.get('audio_features', {})
        
        print(f"\n🎤 Analyzing audio features...")
        print(f"   Speech rate: {audio_features.get('speech_rate', 'N/A')}")
        print(f"   Pitch variance: {audio_features.get('pitch_variance', 'N/A')}")
        
        # Perform audio analysis
        result = audio_analyzer.analyze_audio_features(audio_features)
        
        print(f"   ✅ Result: {result['condition']} ({result['severity']})")
        
        return jsonify(result)
        
    except Exception as e:
        print(f"❌ Error in audio analysis: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/analyze/psychological/combined', methods=['POST'])
def analyze_combined():
    """
    Multi-modal psychological assessment (text + audio)
    
    Request JSON:
    {
        "text": "patient description",
        "audio_features": {...}
    }
    """
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        print(f"\n🔄 Performing multi-modal analysis...")
        
        results = {'success': True, 'modalities': {}}
        
        # Text analysis (if provided)
        if 'text' in data and data['text']:
            text_result = text_analyzer.analyze_text(data['text'])
            results['modalities']['text'] = text_result
            print(f"   Text: {text_result['primary_condition']}")
        
        # Audio analysis (if provided)
        if 'audio_features' in data and data['audio_features']:
            audio_result = audio_analyzer.analyze_audio_features(data['audio_features'])
            results['modalities']['audio'] = audio_result
            print(f"   Audio: {audio_result['condition']}")
        
        # Combine results if both available
        if 'text' in results['modalities'] and 'audio' in results['modalities']:
            combined = _combine_assessments(
                results['modalities']['text'],
                results['modalities']['audio']
            )
            results['combined_assessment'] = combined
            print(f"   Combined: {combined['final_condition']}")
        
        results['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        return jsonify(results)
        
    except Exception as e:
        print(f"❌ Error in combined analysis: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

def _combine_assessments(text_result, audio_result):
    """Combine text and audio assessment results"""
    
    # Extract conditions
    text_condition = text_result.get('primary_condition', '')
    audio_condition = audio_result.get('condition', '')
    
    # Determine if they agree
    conditions_match = any([
        'depression' in text_condition.lower() and 'depression' in audio_condition.lower(),
        'anxiety' in text_condition.lower() and 'anxiety' in audio_condition.lower(),
        'ptsd' in text_condition.lower() and 'ptsd' in audio_condition.lower()
    ])
    
    if conditions_match:
        # Both modalities agree - high confidence
        return {
            'final_condition': text_condition,
            'agreement': 'High - Both text and voice analysis concur',
            'confidence': 'Very High (95%+)',
            'severity': max(text_result.get('severity', 'Moderate'), 
                          audio_result.get('severity', 'Moderate'),
                          key=lambda x: {'Low': 0, 'Mild': 1, 'Moderate': 2, 'High': 3}.get(x, 1)),
            'recommendation': 'Strong multi-modal indicators suggest immediate professional evaluation.'
        }
    else:
        # Different conditions detected
        return {
            'final_condition': 'Mixed Indicators',
            'agreement': f'Text suggests {text_condition}, Voice suggests {audio_condition}',
            'confidence': 'Moderate (70-80%)',
            'severity': 'Moderate',
            'recommendation': 'Multiple symptom domains detected. Comprehensive psychiatric evaluation recommended.'
        }

@app.route('/api/generate/synthetic-data', methods=['GET'])
def generate_synthetic_data():
    """Generate synthetic training dataset"""
    try:
        # Get parameters
        samples_per_condition = int(request.args.get('samples', 10))
        
        if samples_per_condition > 100:
            return jsonify({'error': 'Maximum 100 samples per condition'}), 400
        
        print(f"\n🔧 Generating synthetic dataset ({samples_per_condition} samples/condition)...")
        
        # Generate dataset
        dataset = data_generator.generate_training_dataset(samples_per_condition)
        
        # Save to file
        filename = f"synthetic_dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        filepath = os.path.join(DATA_DIR, filename)
        
        with open(filepath, 'w') as f:
            json.dump(dataset, f, indent=2)
        
        print(f"   ✅ Dataset saved: {filename}")
        
        return jsonify({
            'success': True,
            'filename': filename,
            'filepath': filepath,
            'metadata': dataset['metadata'],
            'sample_count': {
                'text': sum(len(samples) for samples in dataset['text_samples'].values()),
                'audio': sum(len(samples) for samples in dataset['audio_samples'].values())
            }
        })
        
    except Exception as e:
        print(f"❌ Error generating data: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/generate/test-samples', methods=['GET'])
def get_test_samples():
    """Get sample text and audio data for testing"""
    try:
        condition = request.args.get('condition', 'depression')
        
        if condition not in ['depression', 'anxiety', 'ptsd', 'stress', 'normal']:
            return jsonify({'error': 'Invalid condition'}), 400
        
        # Generate samples
        text_samples = data_generator.generate_text_samples(condition, 3)
        audio_samples = data_generator.generate_audio_features(condition, 3)
        
        return jsonify({
            'success': True,
            'condition': condition,
            'text_samples': text_samples,
            'audio_samples': audio_samples
        })
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == "__main__":
    print("\n" + "="*70)
    print("🚀 TraumaSense AI - Enhanced Psychological Assessment Backend")
    print("="*70)
    print("📊 Features:")
    print("   ✅ Advanced text-based NLP analysis")
    print("   ✅ Audio-based voice prosody analysis")
    print("   ✅ Multi-modal assessment integration")
    print("   ✅ Synthetic data generation")
    print("   ✅ Crisis marker detection")
    print("="*70)
    print("🌐 Server: http://localhost:5001")
    print("="*70)
    print()
    
    app.run(
        debug=True,
        host='0.0.0.0',
        port=5001,
        use_reloader=False
    )