import torch
import torch.nn as nn
import librosa
import numpy as np
from transformers import Wav2Vec2FeatureExtractor, WavLMModel

class FormantSOTAEngine(nn.Module):
    """
    State-of-the-Art (2025) Shared Front-End Late Fusion Architecture.
    
    Instead of running 3 massive Transformers sequentially, we run ONE 
    powerful Self-Supervised foundation model (WavLM) to extract rich 
    acoustic embeddings. 
    
    Those embeddings are passed to lightweight task-specific heads (Emotion & Spoofing),
    and then fused mathematically by a Neural Orchestrator (MLP).
    """
    def __init__(self, use_mps=False):
        super(FormantSOTAEngine, self).__init__()
        
        self.device = torch.device("mps" if use_mps and torch.backends.mps.is_available() else "cpu")
        print(f"[Formant AI] Initializing SOTA WavLM Architecture on {self.device}...")
        
        # 1. The Shared Front-End (WavLM)
        # WavLM is heavily optimized for speech separation and anti-spoofing
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")
        self.shared_backbone = WavLMModel.from_pretrained("microsoft/wavlm-base-plus")
        
        hidden_size = self.shared_backbone.config.hidden_size # Usually 768
        
        # 2. Task-Specific Heads (Simulating AASIST / Emotion Classifiers)
        # Emotion Head outputs 4 logits (Neutral, Happy, Angry, Sad)
        self.emotion_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 4)
        )
        
        # Spoof Head outputs 2 logits (Real, Fake)
        self.spoof_head = nn.Sequential(
            nn.Linear(hidden_size, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)
        )
        
        # 3. Neural Orchestrator (Late Fusion Layer)
        # Fuses the 4 Emotion logits + 2 Spoof logits to predict Final Risk
        self.fusion_layer = nn.Sequential(
            nn.Linear(4 + 2, 64),
            nn.ReLU(),
            nn.Linear(64, 3) # Outputs 3 Risk Levels: LOW, HIGH, CRITICAL
        )
        
        self.to(self.device)
        self.eval() # Set to evaluation mode
        print("[Formant AI] SOTA Architecture Loaded Successfully.")

    def extract_features(self, audio_path):
        """Loads and converts audio to the 16kHz array WavLM expects."""
        speech_array, sr = librosa.load(audio_path, sr=16000)
        inputs = self.processor(speech_array, sampling_rate=16000, return_tensors="pt", padding=True)
        return inputs.input_values.to(self.device)

    def forward(self, input_values):
        """The mathematical forward pass of the neural network."""
        with torch.no_grad():
            # 1. Extract shared embeddings from WavLM
            outputs = self.shared_backbone(input_values)
            # Take the mean of the hidden states over the time sequence
            shared_embeddings = outputs.last_hidden_state.mean(dim=1)
            
            # 2. Branch out to Task Heads
            emotion_logits = self.emotion_head(shared_embeddings)
            spoof_logits = self.spoof_head(shared_embeddings)
            
            # 3. Concatenate for Late Fusion
            combined_features = torch.cat((emotion_logits, spoof_logits), dim=1)
            
            # 4. Neural Orchestrator determines final risk
            risk_logits = self.fusion_layer(combined_features)
            
            # Convert logits to probabilities
            emotion_probs = torch.softmax(emotion_logits, dim=1).cpu().numpy()[0]
            spoof_probs = torch.softmax(spoof_logits, dim=1).cpu().numpy()[0]
            risk_probs = torch.softmax(risk_logits, dim=1).cpu().numpy()[0]
            
        return emotion_probs, spoof_probs, risk_probs

    def analyze_audio(self, audio_path):
        """
        Public API for the engine. Returns the structured JSON payload.
        (Note: In a real commercial environment, this model would first be 
        fine-tuned on ASVspoof data. This returns the untuned forward pass).
        """
        import time
        start_time = time.time()
        
        input_values = self.extract_features(audio_path)
        emotion_probs, spoof_probs, risk_probs = self.forward(input_values)
        
        # Map indices to human-readable labels
        emotions = ["Neutral", "Happy", "Angry", "Sad"]
        risks = ["LOW", "HIGH", "CRITICAL"]
        
        highest_risk_idx = np.argmax(risk_probs)
        overall_risk = risks[highest_risk_idx]
        
        active_flags = []
        if spoof_probs[1] > 0.8: # Index 1 is Fake
            active_flags.append("SYNTHETIC_AUDIO_DETECTED")
        if emotion_probs[2] > 0.6: # Index 2 is Angry
            active_flags.append("HIGH_AGGRESSION")

        return {
            "processing_time_sec": round(time.time() - start_time, 3),
            "risk_assessment": {
                "overall_risk_level": overall_risk,
                "active_flags": active_flags
            },
            "ensemble_metrics": {
                "synthetic_probability": round(float(spoof_probs[1]), 3),
                "emotion_profile": {
                    emotions[i]: round(float(emotion_probs[i]), 3) for i in range(4)
                },
                "fusion_confidence": round(float(risk_probs[highest_risk_idx]), 3)
            }
        }

if __name__ == "__main__":
    # Test the SOTA architecture instantly
    engine = FormantSOTAEngine()
    print("Engine instantiated. Ready for fine-tuning on ASVspoof data!")
