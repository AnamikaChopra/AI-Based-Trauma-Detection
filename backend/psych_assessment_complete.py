"""
TraumaSense AI - COMPREHENSIVE PSYCHOLOGICAL ASSESSMENT MODULE
Features:
1. Advanced Text-based Analysis (Enhanced NLP + Sentiment)
2. Audio-based Voice Analysis (Prosody, Emotion, Speech patterns)
3. Synthetic Data Generator for Training
4. Multi-modal Integration
"""

import numpy as np
import json
from datetime import datetime
import os
import re
from collections import Counter

# ============================================================================
# 1. ENHANCED TEXT-BASED PSYCHOLOGICAL ASSESSMENT
# ============================================================================

class AdvancedTextPsychAssessment:
    """
    Advanced text-based psychological trauma detection
    Uses multiple analysis techniques:
    - Keyword frequency analysis
    - Sentiment analysis
    - Linguistic pattern detection
    - Emotional intensity scoring
    """
    
    def __init__(self):
        # Comprehensive keyword dictionaries
        self.keywords = {
            'depression': {
                'primary': ['depressed', 'depression', 'hopeless', 'worthless', 'suicide', 
                           'suicidal', 'kill myself', 'end it all', 'no point'],
                'secondary': ['sad', 'empty', 'numb', 'cry', 'crying', 'tears', 'give up',
                            'meaningless', 'alone', 'isolated', 'dark', 'heavy'],
                'severity_markers': ['death wish', 'want to die', 'better off dead', 
                                   'cant go on', 'end my life']
            },
            'anxiety': {
                'primary': ['anxious', 'anxiety', 'panic', 'panicking', 'worry', 'worried',
                           'fear', 'scared', 'terrified', 'nervous'],
                'secondary': ['cant breathe', 'heart racing', 'sweating', 'shaking', 
                            'trembling', 'restless', 'tense', 'on edge', 'afraid'],
                'severity_markers': ['panic attack', 'cant calm down', 'losing control',
                                   'going crazy']
            },
            'ptsd': {
                'primary': ['trauma', 'traumatic', 'ptsd', 'flashback', 'flashbacks',
                           'nightmare', 'nightmares', 'triggered', 'reliving'],
                'secondary': ['haunted', 'cant forget', 'keeps coming back', 'vivid memories',
                            'scared to sleep', 'hypervigilant', 'on guard', 'startle'],
                'severity_markers': ['cant escape', 'happening again', 'back there',
                                   'like it never ended']
            },
            'stress': {
                'primary': ['stress', 'stressed', 'overwhelmed', 'pressure', 'burden',
                           'too much', 'cant handle', 'exhausted'],
                'secondary': ['burnt out', 'overworked', 'cant cope', 'breaking point',
                            'stretched thin', 'drowning', 'suffocating'],
                'severity_markers': ['breaking down', 'falling apart', 'cant take it']
            }
        }
        
        # Emotional intensity words
        self.intensity_modifiers = {
            'high': ['extremely', 'very', 'so', 'incredibly', 'really', 'totally',
                    'completely', 'absolutely', 'utterly', 'deeply'],
            'negation': ['not', 'never', 'no', 'dont', 'cant', 'wont', 'nothing']
        }
        
    def analyze_text(self, text):
        """
        Comprehensive text analysis
        Returns detailed psychological assessment
        """
        if not text or len(text.strip()) < 10:
            return {
                'error': 'Text too short for analysis',
                'min_length': 10
            }
        
        # Preprocess text
        text_lower = text.lower()
        
        # Calculate scores for each condition
        scores = {}
        details = {}
        
        for condition, keywords in self.keywords.items():
            score_data = self._calculate_condition_score(text_lower, keywords)
            scores[condition] = score_data['total_score']
            details[condition] = score_data
        
        # Sentiment analysis
        sentiment = self._analyze_sentiment(text_lower)
        
        # Determine primary condition
        primary_condition = self._determine_primary_condition(scores, details)
        
        # Calculate confidence
        confidence = self._calculate_confidence(scores, primary_condition)
        
        # Generate detailed report
        result = {
            'success': True,
            'primary_condition': primary_condition['name'],
            'severity': primary_condition['severity'],
            'confidence': f"{confidence}%",
            'sentiment_score': sentiment['score'],
            'sentiment_label': sentiment['label'],
            'detailed_scores': {
                'depression': f"{scores['depression']:.1f}",
                'anxiety': f"{scores['anxiety']:.1f}",
                'ptsd': f"{scores['ptsd']:.1f}",
                'stress': f"{scores['stress']:.1f}"
            },
            'detected_indicators': primary_condition['indicators'],
            'risk_factors': primary_condition['risk_factors'],
            'recommendation': primary_condition['recommendation'],
            'analysis_details': {
                'word_count': len(text.split()),
                'emotional_intensity': sentiment['intensity'],
                'crisis_markers': self._detect_crisis_markers(text_lower)
            },
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        return result
    
    def _calculate_condition_score(self, text, keywords):
        """Calculate score for a specific condition"""
        primary_count = sum(1 for kw in keywords['primary'] if kw in text)
        secondary_count = sum(1 for kw in keywords['secondary'] if kw in text)
        severity_count = sum(1 for kw in keywords['severity_markers'] if kw in text)
        
        # Calculate weighted score
        total_score = (primary_count * 3.0) + (secondary_count * 1.5) + (severity_count * 5.0)
        
        # Check for intensity modifiers near keywords
        intensity_boost = self._check_intensity_modifiers(text, keywords['primary'])
        total_score += intensity_boost
        
        return {
            'total_score': total_score,
            'primary_count': primary_count,
            'secondary_count': secondary_count,
            'severity_count': severity_count,
            'intensity_boost': intensity_boost
        }
    
    def _check_intensity_modifiers(self, text, keywords):
        """Check for intensity modifiers near keywords"""
        boost = 0
        words = text.split()
        
        for i, word in enumerate(words):
            if any(kw in word for kw in keywords):
                # Check surrounding words
                context = words[max(0, i-2):min(len(words), i+3)]
                if any(mod in ' '.join(context) for mod in self.intensity_modifiers['high']):
                    boost += 0.5
        
        return boost
    
    def _analyze_sentiment(self, text):
        """Simple sentiment analysis"""
        positive_words = ['happy', 'good', 'great', 'better', 'improving', 'hopeful',
                         'positive', 'fine', 'okay', 'well', 'grateful']
        negative_words = ['bad', 'worse', 'awful', 'terrible', 'horrible', 'painful',
                         'suffering', 'miserable', 'devastated', 'destroyed']
        
        pos_count = sum(1 for word in positive_words if word in text)
        neg_count = sum(1 for word in negative_words if word in text)
        
        # Calculate sentiment score (-1 to +1)
        total = pos_count + neg_count
        if total == 0:
            score = 0
        else:
            score = (pos_count - neg_count) / total
        
        # Determine label and intensity
        if score > 0.3:
            label = 'Positive'
            intensity = 'Low concern'
        elif score > -0.3:
            label = 'Neutral'
            intensity = 'Moderate concern'
        else:
            label = 'Negative'
            intensity = 'High concern'
        
        return {
            'score': round(score, 2),
            'label': label,
            'intensity': intensity
        }
    
    def _determine_primary_condition(self, scores, details):
        """Determine primary psychological condition based on scores"""
        
        # Priority order based on clinical severity
        priority_order = ['depression', 'ptsd', 'anxiety', 'stress']
        
        # Get condition with highest score following priority
        max_score = 0
        primary = None
        
        for condition in priority_order:
            if scores[condition] > max_score:
                max_score = scores[condition]
                primary = condition
        
        # Determine severity and generate report
        if primary is None or max_score < 2.0:
            return {
                'name': 'No Significant Psychological Distress',
                'severity': 'Low',
                'indicators': [],
                'risk_factors': ['Minimal symptom indicators detected'],
                'recommendation': 'Continue regular self-care and monitoring. Seek help if symptoms develop or worsen.'
            }
        
        # Get details for primary condition
        detail = details[primary]
        
        # Determine severity
        if detail['severity_count'] > 0 or max_score > 10:
            severity = 'High'
        elif detail['primary_count'] >= 2 or max_score > 6:
            severity = 'Moderate to High'
        elif max_score > 3:
            severity = 'Moderate'
        else:
            severity = 'Mild to Moderate'
        
        # Generate condition-specific report
        condition_info = self._get_condition_info(primary, severity, detail)
        
        return condition_info
    
    def _get_condition_info(self, condition, severity, detail):
        """Get detailed information for specific condition"""
        
        condition_map = {
            'depression': {
                'name': 'Major Depressive Disorder',
                'indicators': [
                    f"{detail['primary_count']} primary depressive symptoms",
                    f"{detail['secondary_count']} secondary symptoms",
                    f"Severity markers: {detail['severity_count']}"
                ],
                'risk_factors': [
                    'Persistent sad mood or hopelessness',
                    'Loss of interest or pleasure',
                    'Potential suicidal ideation' if detail['severity_count'] > 0 else 'Sleep or appetite changes'
                ],
                'recommendation': 'URGENT: Immediate psychiatric consultation required. ' +
                                 ('Crisis hotline recommended if suicidal thoughts present.' 
                                  if detail['severity_count'] > 0 
                                  else 'Professional mental health evaluation within 48 hours.')
            },
            'anxiety': {
                'name': 'Generalized Anxiety Disorder',
                'indicators': [
                    f"{detail['primary_count']} primary anxiety symptoms",
                    f"{detail['secondary_count']} secondary symptoms",
                    f"Panic indicators: {detail['severity_count']}"
                ],
                'risk_factors': [
                    'Excessive worry or fear',
                    'Physical anxiety symptoms',
                    'Panic attacks' if detail['severity_count'] > 0 else 'Restlessness or tension'
                ],
                'recommendation': 'Mental health consultation recommended. ' +
                                 ('Consider immediate evaluation if experiencing panic attacks.' 
                                  if detail['severity_count'] > 0 
                                  else 'Anxiety management therapy and coping strategies.')
            },
            'ptsd': {
                'name': 'Post-Traumatic Stress Disorder (PTSD)',
                'indicators': [
                    f"{detail['primary_count']} trauma-related symptoms",
                    f"{detail['secondary_count']} PTSD symptoms",
                    f"Severity markers: {detail['severity_count']}"
                ],
                'risk_factors': [
                    'Intrusive trauma memories',
                    'Nightmares or flashbacks',
                    'Severe re-experiencing' if detail['severity_count'] > 0 else 'Avoidance behaviors'
                ],
                'recommendation': 'Trauma-specialized therapy strongly recommended. ' +
                                 ('Immediate psychiatric consultation for severe symptoms.' 
                                  if detail['severity_count'] > 0 
                                  else 'Consider EMDR or trauma-focused CBT.')
            },
            'stress': {
                'name': 'Chronic Stress Response',
                'indicators': [
                    f"{detail['primary_count']} stress indicators",
                    f"{detail['secondary_count']} related symptoms",
                    f"Crisis markers: {detail['severity_count']}"
                ],
                'risk_factors': [
                    'Feeling overwhelmed',
                    'Difficulty coping with demands',
                    'Risk of burnout' if detail['severity_count'] > 0 else 'Work-life imbalance'
                ],
                'recommendation': 'Stress management counseling recommended. ' +
                                 ('Urgent intervention if approaching breakdown.' 
                                  if detail['severity_count'] > 0 
                                  else 'Relaxation techniques and workload adjustment.')
            }
        }
        
        info = condition_map[condition].copy()
        info['severity'] = severity
        
        return info
    
    def _calculate_confidence(self, scores, primary_condition):
        """Calculate confidence score"""
        if primary_condition['name'] == 'No Significant Psychological Distress':
            return 65
        
        # Get max score
        max_score = max(scores.values())
        
        # Base confidence on score magnitude
        if max_score > 15:
            confidence = min(95, 75 + (max_score - 15) * 2)
        elif max_score > 10:
            confidence = min(90, 70 + (max_score - 10) * 3)
        elif max_score > 6:
            confidence = min(85, 65 + (max_score - 6) * 3)
        elif max_score > 3:
            confidence = min(80, 60 + (max_score - 3) * 3)
        else:
            confidence = min(75, 55 + max_score * 3)
        
        return int(confidence)
    
    def _detect_crisis_markers(self, text):
        """Detect immediate crisis markers"""
        crisis_phrases = [
            'suicide plan', 'kill myself', 'end my life', 'want to die',
            'better off dead', 'hurting myself', 'self harm', 'overdose',
            'tonight', 'right now', 'cant take it anymore'
        ]
        
        detected = [phrase for phrase in crisis_phrases if phrase in text]
        
        if detected:
            return {
                'crisis_detected': True,
                'markers': detected,
                'action': 'IMMEDIATE CRISIS INTERVENTION REQUIRED - Contact emergency services'
            }
        
        return {
            'crisis_detected': False,
            'markers': [],
            'action': 'Standard assessment and follow-up'
        }


# ============================================================================
# 2. AUDIO-BASED VOICE ANALYSIS
# ============================================================================

class AudioPsychAssessment:
    """
    Audio-based psychological assessment through voice analysis
    Analyzes:
    - Speech rate and pauses
    - Pitch variation
    - Energy/loudness
    - Voice tremor/shakiness
    """
    
    def __init__(self):
        # Normal baseline ranges
        self.baselines = {
            'speech_rate': (120, 180),  # words per minute
            'pitch_variance': (20, 60),  # Hz
            'energy_mean': (0.3, 0.7),   # normalized
            'pause_ratio': (0.15, 0.35)  # ratio of speech time
        }
    
    def analyze_audio_features(self, audio_features):
        """
        Analyze pre-extracted audio features
        
        Expected features dict:
        {
            'speech_rate': float,  # words per minute
            'pitch_mean': float,   # Hz
            'pitch_variance': float,  # Hz
            'energy_mean': float,  # 0-1
            'pause_ratio': float,  # 0-1
            'voice_tremor': float  # 0-1
        }
        """
        
        # Calculate deviations from normal
        indicators = self._calculate_indicators(audio_features)
        
        # Classify condition based on voice patterns
        classification = self._classify_from_voice(indicators)
        
        return {
            'success': True,
            'condition': classification['condition'],
            'severity': classification['severity'],
            'confidence': classification['confidence'],
            'voice_indicators': indicators,
            'interpretation': classification['interpretation'],
            'recommendation': classification['recommendation'],
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
    
    def _calculate_indicators(self, features):
        """Calculate psychological indicators from voice features"""
        indicators = {}
        
        # Speech rate analysis
        rate = features.get('speech_rate', 150)
        if rate < 100:
            indicators['speech_rate'] = 'Very slow (depression indicator)'
        elif rate < 120:
            indicators['speech_rate'] = 'Slow (possible depression/fatigue)'
        elif rate > 200:
            indicators['speech_rate'] = 'Very fast (anxiety/mania indicator)'
        elif rate > 180:
            indicators['speech_rate'] = 'Fast (possible anxiety)'
        else:
            indicators['speech_rate'] = 'Normal'
        
        # Pitch variance (emotional expression)
        pitch_var = features.get('pitch_variance', 40)
        if pitch_var < 15:
            indicators['emotional_expression'] = 'Flat affect (depression indicator)'
        elif pitch_var < 25:
            indicators['emotional_expression'] = 'Reduced expression'
        elif pitch_var > 70:
            indicators['emotional_expression'] = 'High variability (anxiety indicator)'
        else:
            indicators['emotional_expression'] = 'Normal'
        
        # Energy/loudness
        energy = features.get('energy_mean', 0.5)
        if energy < 0.2:
            indicators['energy'] = 'Very low (severe depression/fatigue)'
        elif energy < 0.3:
            indicators['energy'] = 'Low (depression indicator)'
        elif energy > 0.8:
            indicators['energy'] = 'Very high (agitation indicator)'
        else:
            indicators['energy'] = 'Normal'
        
        # Pause patterns
        pause_ratio = features.get('pause_ratio', 0.25)
        if pause_ratio > 0.45:
            indicators['pause_pattern'] = 'Excessive pauses (cognitive difficulty)'
        elif pause_ratio > 0.35:
            indicators['pause_pattern'] = 'Frequent pauses'
        elif pause_ratio < 0.10:
            indicators['pause_pattern'] = 'Minimal pauses (pressure of speech)'
        else:
            indicators['pause_pattern'] = 'Normal'
        
        # Voice tremor
        tremor = features.get('voice_tremor', 0.0)
        if tremor > 0.7:
            indicators['tremor'] = 'Severe tremor (anxiety/fear)'
        elif tremor > 0.4:
            indicators['tremor'] = 'Noticeable tremor (anxiety indicator)'
        else:
            indicators['tremor'] = 'Minimal tremor'
        
        return indicators
    
    def _classify_from_voice(self, indicators):
        """Classify psychological condition from voice indicators"""
        
        # Count indicators for each condition
        depression_score = 0
        anxiety_score = 0
        
        # Depression indicators
        if 'slow' in indicators.get('speech_rate', '').lower():
            depression_score += 2
        if 'flat' in indicators.get('emotional_expression', '').lower() or \
           'reduced' in indicators.get('emotional_expression', '').lower():
            depression_score += 2
        if 'low' in indicators.get('energy', '').lower():
            depression_score += 2
        if 'excessive' in indicators.get('pause_pattern', '').lower():
            depression_score += 1
        
        # Anxiety indicators
        if 'fast' in indicators.get('speech_rate', '').lower():
            anxiety_score += 2
        if 'high variability' in indicators.get('emotional_expression', '').lower():
            anxiety_score += 1
        if 'agitation' in indicators.get('energy', '').lower():
            anxiety_score += 1
        if 'tremor' in indicators.get('tremor', '').lower() and \
           'minimal' not in indicators.get('tremor', '').lower():
            anxiety_score += 2
        if 'minimal pauses' in indicators.get('pause_pattern', '').lower():
            anxiety_score += 1
        
        # Determine primary condition
        if depression_score == 0 and anxiety_score == 0:
            return {
                'condition': 'Normal Voice Patterns',
                'severity': 'Low',
                'confidence': '65%',
                'interpretation': 'Voice analysis shows normal speech patterns without significant distress indicators.',
                'recommendation': 'No immediate concerns from voice analysis. Continue monitoring if other symptoms present.'
            }
        elif depression_score > anxiety_score:
            severity = 'High' if depression_score >= 5 else 'Moderate' if depression_score >= 3 else 'Mild'
            confidence = min(90, 60 + depression_score * 5)
            return {
                'condition': 'Depression Indicators',
                'severity': severity,
                'confidence': f'{confidence}%',
                'interpretation': f'Voice shows {depression_score} depression-associated patterns: slow speech, low energy, flat affect.',
                'recommendation': 'Voice patterns suggest depressive symptoms. Recommend clinical interview and mental health evaluation.'
            }
        else:
            severity = 'High' if anxiety_score >= 5 else 'Moderate' if anxiety_score >= 3 else 'Mild'
            confidence = min(90, 60 + anxiety_score * 5)
            return {
                'condition': 'Anxiety Indicators',
                'severity': severity,
                'confidence': f'{confidence}%',
                'interpretation': f'Voice shows {anxiety_score} anxiety-associated patterns: rapid speech, voice tremor, agitation.',
                'recommendation': 'Voice patterns suggest anxiety. Recommend anxiety screening and mental health consultation.'
            }


# ============================================================================
# 3. SYNTHETIC DATA GENERATOR
# ============================================================================

class SyntheticDataGenerator:
    """
    Generate synthetic psychological assessment data for:
    - Training text classifiers
    - Testing audio analysis
    - Demonstration purposes
    """
    
    def __init__(self):
        self.text_templates = {
            'depression': [
                "I feel so {intensity} depressed lately. Everything seems {negative_descriptor} and I can't find any joy in things I used to love. Some days I just {action} and wonder if there's any point to {activity}.",
                "The {negative_descriptor} feeling won't go away. I'm constantly {depressive_symptom} and I feel {emotion}. I've been having thoughts about {thought} which scares me.",
                "{time_phrase}, I wake up feeling {negative_descriptor}. Getting out of bed is {difficulty} and I just want to {desire}. Life feels {negative_descriptor} and {negative_descriptor}."
            ],
            'anxiety': [
                "I'm feeling {intensity} anxious all the time. My heart is {physical_symptom} and I can't {inability}. I worry about {worry_topic} constantly and it's {negative_descriptor}.",
                "The panic attacks have been {frequency}. I get this {intensity} fear that {fear_content} and my {body_part} starts {physical_symptom}. I feel like I'm {anxiety_symptom}.",
                "I can't stop worrying about {worry_topic}. I'm always {anxiety_state} and on edge. Sometimes I feel like {fear_content} and I can't {calming_action}."
            ],
            'ptsd': [
                "I keep having these {intensity} flashbacks to {trauma_event}. It's like {experience} and I can't {escape_action}. The nightmares are {frequency} and I'm {ptsd_symptom}.",
                "Since {trauma_event}, I can't {normal_activity}. I keep {ptsd_symptom} and feeling like {fear_content}. Every time I {trigger_situation}, it all comes back.",
                "The memories of {trauma_event} won't leave me alone. I'm constantly {ptsd_symptom} and I can't {normal_activity}. I feel {emotion} and {negative_descriptor}."
            ],
            'stress': [
                "I'm feeling {intensity} overwhelmed with {stressor}. There's just {intensity} {stressor} and I can't {coping_action}. I'm {stress_symptom} and feeling {emotion}.",
                "The pressure from {stressor} is {negative_descriptor}. I'm {stress_symptom} and I can't {normal_activity}. I feel like I'm {stress_state} and barely {coping_action}.",
                "{time_phrase}, I've been dealing with {intensity} {stressor}. It's gotten to the point where I'm {stress_symptom} and I can't {normal_activity}. I'm just {stress_state}."
            ],
            'normal': [
                "I'm doing {positive_descriptor} overall. Work has been {neutral_descriptor} but I'm managing {positive_descriptor}. I've been {positive_activity} and feeling {positive_emotion}.",
                "Things are going {positive_descriptor}. I had some {minor_issue} but nothing {negative_descriptor}. I'm {positive_activity} and generally feeling {positive_emotion}.",
                "Life is {neutral_descriptor} right now. Some days are {positive_descriptor}, some are {neutral_descriptor}, but I'm {coping_well}. I've been {positive_activity} which helps."
            ]
        }
        
        self.fill_words = {
            'intensity': ['so', 'really', 'very', 'extremely', 'incredibly'],
            'negative_descriptor': ['hopeless', 'meaningless', 'empty', 'dark', 'heavy', 'overwhelming'],
            'positive_descriptor': ['well', 'fine', 'good', 'okay', 'pretty well'],
            'neutral_descriptor': ['busy', 'normal', 'usual', 'the same', 'stable'],
            'depressive_symptom': ['crying for no reason', 'feeling worthless', 'having no energy'],
            'anxiety_symptom': ['losing control', 'going crazy', 'having a breakdown'],
            'ptsd_symptom': ['hypervigilant', 'scared to sleep', 'avoiding everything'],
            'stress_symptom': ['exhausted', 'burnt out', 'stretched too thin', 'breaking down'],
            'physical_symptom': ['racing', 'pounding', 'trembling', 'shaking'],
            'emotion': ['alone', 'scared', 'numb', 'worthless', 'hopeless'],
            'positive_emotion': ['content', 'peaceful', 'satisfied', 'grateful'],
            'action': ['lie in bed', 'stare at the wall', 'cry'],
            'positive_activity': ['exercising', 'spending time with friends', 'working on hobbies'],
            'worry_topic': ['everything', 'my health', 'my family', 'the future', 'work'],
            'stressor': ['work demands', 'family issues', 'financial problems', 'health concerns'],
            'trauma_event': ['the accident', 'what happened', 'that night', 'the incident'],
            'time_phrase': ['Every morning', 'For weeks now', 'Lately', 'Recently'],
            'frequency': ['getting worse', 'happening more often', 'constant now'],
            'difficulty': ['so hard', 'nearly impossible', 'exhausting'],
            'desire': ['stay in bed', 'give up', 'not exist'],
            'thought': ['ending it all', 'not being here', 'suicide'],
            'inability': ['calm down', 'relax', 'breathe normally'],
            'anxiety_state': ['tense', 'nervous', 'on edge', 'panicked'],
            'stress_state': ['falling apart', 'drowning', 'at my breaking point'],
            'fear_content': ['something terrible will happen', 'I\'m going to die', 'I\'m in danger'],
            'body_part': ['chest', 'heart', 'hands', 'whole body'],
            'trigger_situation': ['see something similar', 'hear that sound', 'smell that smell'],
            'escape_action': ['make it stop', 'forget', 'move on'],
            'normal_activity': ['sleep', 'focus', 'relax', 'trust people'],
            'experience': ['it\'s happening again', 'I\'m back there', 'I\'m reliving it'],
            'coping_action': ['keep up', 'handle it all', 'take a break'],
            'coping_well': ['managing okay', 'getting through it', 'doing what I can'],
            'minor_issue': ['stress at work', 'minor conflicts', 'small setbacks'],
            'calming_action': ['calm myself down', 'stop worrying', 'relax']
        }
    
    def generate_text_samples(self, condition, num_samples=10):
        """Generate synthetic text samples for a condition"""
        samples = []
        
        for _ in range(num_samples):
            template = np.random.choice(self.text_templates[condition])
            
            # Fill in placeholders
            text = template
            for key in self.fill_words:
                if '{' + key + '}' in text:
                    replacement = np.random.choice(self.fill_words[key])
                    text = text.replace('{' + key + '}', replacement, 1)
            
            samples.append(text)
        
        return samples
    
    def generate_audio_features(self, condition, num_samples=10):
        """Generate synthetic audio features for a condition"""
        samples = []
        
        for _ in range(num_samples):
            if condition == 'depression':
                features = {
                    'speech_rate': np.random.uniform(80, 120),  # Slower
                    'pitch_mean': np.random.uniform(100, 140),
                    'pitch_variance': np.random.uniform(10, 25),  # Flat affect
                    'energy_mean': np.random.uniform(0.15, 0.35),  # Low energy
                    'pause_ratio': np.random.uniform(0.35, 0.55),  # More pauses
                    'voice_tremor': np.random.uniform(0.0, 0.2)
                }
            elif condition == 'anxiety':
                features = {
                    'speech_rate': np.random.uniform(180, 240),  # Faster
                    'pitch_mean': np.random.uniform(150, 200),
                    'pitch_variance': np.random.uniform(60, 90),  # Variable
                    'energy_mean': np.random.uniform(0.6, 0.9),  # Higher energy
                    'pause_ratio': np.random.uniform(0.05, 0.15),  # Fewer pauses
                    'voice_tremor': np.random.uniform(0.4, 0.8)  # Tremor
                }
            elif condition == 'ptsd':
                features = {
                    'speech_rate': np.random.uniform(90, 140),
                    'pitch_mean': np.random.uniform(120, 160),
                    'pitch_variance': np.random.uniform(30, 60),
                    'energy_mean': np.random.uniform(0.3, 0.6),
                    'pause_ratio': np.random.uniform(0.25, 0.45),
                    'voice_tremor': np.random.uniform(0.3, 0.6)
                }
            elif condition == 'stress':
                features = {
                    'speech_rate': np.random.uniform(140, 190),
                    'pitch_mean': np.random.uniform(130, 170),
                    'pitch_variance': np.random.uniform(35, 65),
                    'energy_mean': np.random.uniform(0.4, 0.7),
                    'pause_ratio': np.random.uniform(0.15, 0.30),
                    'voice_tremor': np.random.uniform(0.1, 0.4)
                }
            else:  # normal
                features = {
                    'speech_rate': np.random.uniform(130, 170),  # Normal
                    'pitch_mean': np.random.uniform(120, 160),
                    'pitch_variance': np.random.uniform(30, 55),  # Normal variation
                    'energy_mean': np.random.uniform(0.4, 0.6),  # Normal energy
                    'pause_ratio': np.random.uniform(0.20, 0.30),  # Normal pauses
                    'voice_tremor': np.random.uniform(0.0, 0.2)  # Minimal tremor
                }
            
            samples.append(features)
        
        return samples
    
    def generate_training_dataset(self, samples_per_condition=50):
        """Generate complete synthetic training dataset"""
        dataset = {
            'text_samples': {},
            'audio_samples': {},
            'metadata': {
                'generated_at': datetime.now().isoformat(),
                'samples_per_condition': samples_per_condition,
                'conditions': ['depression', 'anxiety', 'ptsd', 'stress', 'normal']
            }
        }
        
        for condition in ['depression', 'anxiety', 'ptsd', 'stress', 'normal']:
            dataset['text_samples'][condition] = self.generate_text_samples(
                condition, samples_per_condition
            )
            dataset['audio_samples'][condition] = self.generate_audio_features(
                condition, samples_per_condition
            )
        
        return dataset


# ============================================================================
# TESTING AND DEMO FUNCTIONS
# ============================================================================

def demo_text_analysis():
    """Demo text-based psychological assessment"""
    print("="*70)
    print("TEXT-BASED PSYCHOLOGICAL ASSESSMENT DEMO")
    print("="*70)
    
    analyzer = AdvancedTextPsychAssessment()
    
    test_cases = [
        "I feel extremely depressed and hopeless. I can't find any meaning in life anymore and I've been thinking about suicide.",
        "I'm so anxious all the time. My heart is constantly racing and I can't breathe. I'm having panic attacks every day.",
        "I keep having vivid flashbacks to the accident. The nightmares won't stop and I'm scared to sleep. I feel like it's happening again.",
        "I'm completely overwhelmed with work pressure. I can't handle it all and I feel like I'm breaking down. I'm exhausted.",
        "I'm doing pretty well overall. Work is busy but manageable. I've been exercising and feeling good."
    ]
    
    for i, text in enumerate(test_cases, 1):
        print(f"\n{'='*70}")
        print(f"TEST CASE {i}:")
        print(f"Input: {text[:80]}...")
        print(f"{'='*70}")
        
        result = analyzer.analyze_text(text)
        
        print(f"\nPrimary Condition: {result['primary_condition']}")
        print(f"Severity: {result['severity']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Sentiment: {result['sentiment_label']} ({result['sentiment_score']})")
        print(f"\nDetailed Scores:")
        for condition, score in result['detailed_scores'].items():
            print(f"  {condition.capitalize()}: {score}")
        print(f"\nRecommendation: {result['recommendation']}")
        
        if result['analysis_details']['crisis_markers']['crisis_detected']:
            print(f"\n⚠️  CRISIS ALERT: {result['analysis_details']['crisis_markers']['action']}")

def demo_audio_analysis():
    """Demo audio-based psychological assessment"""
    print("\n" + "="*70)
    print("AUDIO-BASED VOICE ANALYSIS DEMO")
    print("="*70)
    
    analyzer = AudioPsychAssessment()
    generator = SyntheticDataGenerator()
    
    # Generate sample audio features for each condition
    conditions = ['depression', 'anxiety', 'normal']
    
    for condition in conditions:
        features = generator.generate_audio_features(condition, 1)[0]
        
        print(f"\n{'='*70}")
        print(f"CONDITION: {condition.upper()}")
        print(f"{'='*70}")
        print(f"\nVoice Features:")
        print(f"  Speech Rate: {features['speech_rate']:.1f} words/min")
        print(f"  Pitch Variance: {features['pitch_variance']:.1f} Hz")
        print(f"  Energy: {features['energy_mean']:.2f}")
        print(f"  Pause Ratio: {features['pause_ratio']:.2f}")
        print(f"  Voice Tremor: {features['voice_tremor']:.2f}")
        
        result = analyzer.analyze_audio_features(features)
        
        print(f"\nAnalysis Result:")
        print(f"  Detected Condition: {result['condition']}")
        print(f"  Severity: {result['severity']}")
        print(f"  Confidence: {result['confidence']}")
        print(f"  Interpretation: {result['interpretation']}")
        print(f"  Recommendation: {result['recommendation']}")

def demo_synthetic_data():
    """Demo synthetic data generation"""
    print("\n" + "="*70)
    print("SYNTHETIC DATA GENERATION DEMO")
    print("="*70)
    
    generator = SyntheticDataGenerator()
    
    # Generate small dataset
    print("\nGenerating synthetic training dataset...")
    dataset = generator.generate_training_dataset(samples_per_condition=3)
    
    print(f"\nDataset Summary:")
    print(f"Generated: {dataset['metadata']['generated_at']}")
    print(f"Samples per condition: {dataset['metadata']['samples_per_condition']}")
    print(f"Conditions: {', '.join(dataset['metadata']['conditions'])}")
    
    print(f"\n{'='*70}")
    print("SAMPLE TEXT DATA:")
    print(f"{'='*70}")
    
    for condition in ['depression', 'anxiety', 'normal']:
        print(f"\n{condition.upper()}:")
        print(f"  Example: {dataset['text_samples'][condition][0]}")

if __name__ == "__main__":
    # Run all demos
    demo_text_analysis()
    demo_audio_analysis()
    demo_synthetic_data()
    
    print("\n" + "="*70)
    print("ALL DEMOS COMPLETED!")
    print("="*70)