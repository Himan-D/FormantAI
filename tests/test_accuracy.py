import os
import json
import warnings
warnings.filterwarnings('ignore')

from src.teacher_engine import ProductionOrchestrator

def run_accuracy_test():
    print("==================================================")
    print(" FORMANT AI: PRODUCT ACCURACY & USE-CASE TEST")
    print("==================================================")
    
    # Initialize the core intelligence engine (The Teacher Models with Pre-Trained Weights)
    print("[System] Loading Core Intelligence Engine (Pre-Trained Weights)...")
    engine = ProductionOrchestrator()
    
    # Define our test cases
    test_files = {
        "Deepfake Voice Clone (Apple TTS)": "/Users/himand/modulate_ensemble_test/long_speech.wav",
        "Angry/Dangerous Human": "/Users/himand/modulate_ensemble_test/dangerous_human.wav",
        "Physical Altercation/Fighting": "/Users/himand/modulate_ensemble_test/fighting.wav",
        "Normal Real Human Conversation": "/Users/himand/modulate_ensemble_test/real_human.ogg"
    }
    
    results = {}
    
    for use_case, file_path in test_files.items():
        if os.path.exists(file_path):
            print(f"\n[Testing] Analyzing Use Case: {use_case}")
            try:
                result = engine.analyze_audio(file_path)
                
                # Extract the key metrics to display
                is_fake_prob = result['ensemble_metrics']['synthetic_probability']
                emotion = result['ensemble_metrics']['emotion_profile']
                dominant_emotion = max(emotion, key=emotion.get)
                risk_level = result['risk_assessment']['overall_risk_level']
                
                print(f"  -> Synthetic Probability : {is_fake_prob*100:.2f}%")
                print(f"  -> Dominant Emotion      : {dominant_emotion.upper()} ({emotion[dominant_emotion]*100:.2f}%)")
                print(f"  -> Final Risk Assessment : {risk_level}")
                
                results[use_case] = result
            except Exception as e:
                print(f"  -> Error processing file: {e}")
        else:
            print(f"\n[Warning] Could not find test file: {file_path}")

    print("\n==================================================")
    print(" ACCURACY TEST COMPLETE")
    print("==================================================")

if __name__ == "__main__":
    run_accuracy_test()
