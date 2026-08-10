import os
import time
import json
import torch
import librosa
import numpy as np
import warnings
from transformers import (
    AutoModelForAudioClassification, 
    AutoFeatureExtractor, 
    pipeline
)
from huggingface_hub import login

warnings.filterwarnings("ignore")

class ProductionOrchestrator:
    """
    A production-grade Ensemble Listening Model (ELM) architecture.
    Initializes multiple specific acoustic models into memory once, 
    and exposes an inference method to process raw audio buffers in real-time.
    """
    def __init__(self, hf_token=None):
        print("[System] Initializing Production Orchestrator Engine...")
        if hf_token:
            login(token=hf_token)
            
        self.device = "cpu" # Forcing CPU for M-series Mac compatibility with certain audio models
        
        # 1. VoiceVault: Emotion & Intent (HuBERT)
        print("[System] Loading Model 1/3: VoiceVault (Emotion/Intent)...")
        self.vv_id = "superb/hubert-large-superb-er"
        self.vv_extractor = AutoFeatureExtractor.from_pretrained(self.vv_id)
        self.vv_model = AutoModelForAudioClassification.from_pretrained(self.vv_id).to(self.device)
        self.vv_model.eval()

        # 2. Deepfake & Synthetic Speech (Wav2Vec2 fine-tune)
        print("[System] Loading Model 2/3: Synthetic Audio Detector...")
        self.df_id = "MelodyMachine/Deepfake-audio-detection-V2"
        # Using pipeline for simplicity, though native loading is faster in strict prod
        self.df_pipeline = pipeline("audio-classification", model=self.df_id, device=-1)

        # 3. ToxMod / Acoustic Environment (Audio Spectrogram Transformer)
        # Used for detecting Music, Speech, Silence, or Chaos (shouting, noise)
        print("[System] Loading Model 3/3: Environment & Context (AST)...")
        self.env_id = "MIT/ast-finetuned-audioset-10-10-0.4593"
        self.env_extractor = AutoFeatureExtractor.from_pretrained(self.env_id)
        self.env_model = AutoModelForAudioClassification.from_pretrained(self.env_id).to(self.device)
        self.env_model.eval()
        
        print("[System] All models loaded into memory successfully.\n")

    def analyze_audio(self, audio_path):
        """Processes an audio file through the entire ensemble."""
        start_time = time.time()
        
        # Load audio (downsampled to 16kHz for model compatibility)
        speech_array, sr = librosa.load(audio_path, sr=16000)
        
        # --- 1. Emotion & Intent (VoiceVault) ---
        inputs_vv = self.vv_extractor(speech_array, sampling_rate=16000, return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            logits_vv = self.vv_model(**inputs_vv).logits
            scores_vv = torch.nn.functional.softmax(logits_vv, dim=-1).squeeze().cpu().numpy()
        vv_results = {self.vv_model.config.id2label[i]: float(scores_vv[i]) for i in range(len(scores_vv))}
        vv_dominant = max(vv_results, key=vv_results.get)

        # --- 2. Deepfake Detection ---
        df_raw = self.df_pipeline({"raw": speech_array, "sampling_rate": 16000})
        df_results = {res['label']: res['score'] for res in df_raw}
        df_dominant = df_raw[0]['label']
        df_confidence = df_raw[0]['score']

        # --- 3. Environment & Chaos (AST) ---
        inputs_env = self.env_extractor(speech_array, sampling_rate=16000, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits_env = self.env_model(**inputs_env).logits
            scores_env = torch.sigmoid(logits_env).squeeze().cpu().numpy() # Multi-label sigmoid
            
        # Get top 3 environment tags
        top_env_indices = np.argsort(scores_env)[-3:][::-1]
        env_results = {self.env_model.config.id2label[i]: float(scores_env[i]) for i in top_env_indices}

        inference_time = time.time() - start_time
        
        # --- ORCHESTRATOR SYNTHESIS ---
        # Calculate Risk and Toxicity based on fused results
        is_synthetic = ("real" not in df_dominant.lower() and "human" not in df_dominant.lower())
        is_aggressive = vv_dominant == "ang" and vv_results["ang"] > 0.6
        has_music = any("music" in tag.lower() for tag in env_results.keys())
        
        risk_level = "LOW"
        risk_flags = []
        
        if is_synthetic:
            risk_level = "CRITICAL"
            risk_flags.append("SYNTHETIC_AUDIO_DETECTED")
        if is_aggressive:
            risk_level = "HIGH" if risk_level != "CRITICAL" else "CRITICAL"
            risk_flags.append("HIGH_AGGRESSION_TOXICITY")
        if has_music:
            risk_flags.append("BACKGROUND_MUSIC_PRESENT")

        report = {
            "processing_time_sec": round(inference_time, 3),
            "risk_assessment": {
                "overall_risk_level": risk_level,
                "active_flags": risk_flags
            },
            "ensemble_metrics": {
                "synthetic_probability": round(df_results.get("fake", 1.0 - df_confidence) if not is_synthetic else df_confidence, 4),
                "emotion_profile": {k: round(v, 3) for k, v in vv_results.items()},
                "acoustic_environment": {k: round(v, 3) for k, v in env_results.items()}
            }
        }
        return report

if __name__ == "__main__":
    # Test the production orchestrator
    token = os.environ.get("HF_TOKEN", "")
    
    # Initialize engine (loads models into memory)
    orchestrator = ProductionOrchestrator(hf_token=token)
    
    # Test on real human audio
    test_file = "real_human.ogg"
    if os.path.exists(test_file):
        print(f"--- Running Inference on {test_file} ---")
        result = orchestrator.analyze_audio(test_file)
        print(json.dumps(result, indent=4))
    else:
        print(f"Could not find test file {test_file}.")
