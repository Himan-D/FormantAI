import json
import os
from src.engine import FormantSOTAEngine

if __name__ == "__main__":
    print("[Testing] Initializing SOTA Feature-Level Ensemble...")
    engine = FormantSOTAEngine(use_mps=False) # Use CPU for safety during test
    
    test_file = "long_speech.wav"
    if os.path.exists(test_file):
        print(f"\n[Testing] Running inference on {test_file}...")
        result = engine.analyze_audio(test_file)
        
        print("\n==================================================")
        print(" SOTA ARCHITECTURE RESULTS (Untrained Weights)")
        print("==================================================")
        print(json.dumps(result, indent=4))
    else:
        print(f"Test file {test_file} not found.")
