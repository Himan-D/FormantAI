import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np

# Import the architecture we just built
from engine import FormantSOTAEngine

# ==========================================
# 1. The Dataset Loader (Multi-Label Data)
# ==========================================
class AcousticSafetyDataset(Dataset):
    """
    A custom PyTorch Dataset that loads audio files and returns
    THREE labels for multi-task learning.
    """
    def __init__(self, file_paths, labels_emotion, labels_spoof, labels_risk):
        self.file_paths = file_paths
        
        # Labels must be integer class indices
        # Emotion: 0=Neu, 1=Hap, 2=Ang, 3=Sad
        self.labels_emotion = torch.tensor(labels_emotion, dtype=torch.long)
        
        # Spoof: 0=Real, 1=Fake (ASVspoof format)
        self.labels_spoof = torch.tensor(labels_spoof, dtype=torch.long)
        
        # Risk: 0=LOW, 1=HIGH, 2=CRITICAL
        self.labels_risk = torch.tensor(labels_risk, dtype=torch.long)

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        # In a real environment, you load and augment the audio here
        # For this blueprint, we simulate the 16kHz WavLM input tensors
        # WavLM expects raw waveform arrays.
        simulated_audio_tensor = torch.randn(1, 16000) # 1 second of audio
        
        return (simulated_audio_tensor, 
                self.labels_emotion[idx], 
                self.labels_spoof[idx], 
                self.labels_risk[idx])

# ==========================================
# 2. The Multi-Task Training Loop
# ==========================================
def train_model():
    print("[Trainer] Initializing Formant AI Late Fusion Training Pipeline...")
    
    # 1. Initialize the SOTA Engine
    model = FormantSOTAEngine(use_mps=True)
    model.train() # Set to training mode
    
    # 2. Define Multi-Task Loss Functions
    # Because we have 3 outputs, we calculate 3 separate losses and sum them.
    criterion_emotion = nn.CrossEntropyLoss()
    criterion_spoof = nn.CrossEntropyLoss()
    criterion_risk = nn.CrossEntropyLoss()
    
    # 3. Setup Optimizer
    # We freeze the WavLM backbone to save RAM, and only train the specialized heads!
    for param in model.shared_backbone.parameters():
        param.requires_grad = False
        
    optimizer = optim.AdamW([
        {'params': model.emotion_head.parameters(), 'lr': 1e-4},
        {'params': model.spoof_head.parameters(), 'lr': 1e-4},
        {'params': model.fusion_layer.parameters(), 'lr': 1e-3} # Fusion learns faster
    ])

    # 4. Simulate Dataloader
    dataset = AcousticSafetyDataset(
        file_paths=["audio1.wav", "audio2.wav", "audio3.wav", "audio4.wav"],
        labels_emotion=[0, 2, 1, 2],
        labels_spoof=[1, 0, 0, 1],
        labels_risk=[1, 2, 0, 2]
    )
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)

    # 5. The Training Loop
    epochs = 5
    for epoch in range(epochs):
        total_loss = 0.0
        
        for batch_idx, (audio_inputs, label_emo, label_spoof, label_risk) in enumerate(dataloader):
            optimizer.zero_grad()
            
            # Send data to device
            audio_inputs = audio_inputs.to(model.device)
            label_emo = label_emo.to(model.device)
            label_spoof = label_spoof.to(model.device)
            label_risk = label_risk.to(model.device)

            # --- FORWARD PASS ---
            # Extract features from WavLM
            shared_embeddings = model.shared_backbone(audio_inputs.squeeze(1)).last_hidden_state.mean(dim=1)
            
            # Pass through specialized heads
            logits_emo = model.emotion_head(shared_embeddings)
            logits_spoof = model.spoof_head(shared_embeddings)
            
            # Concatenate for Late Fusion
            combined_features = torch.cat((logits_emo, logits_spoof), dim=1)
            logits_risk = model.fusion_layer(combined_features)
            
            # --- CALCULATE MULTI-TASK LOSS ---
            loss_emo = criterion_emotion(logits_emo, label_emo)
            loss_spoof = criterion_spoof(logits_spoof, label_spoof)
            loss_risk = criterion_risk(logits_risk, label_risk)
            
            # Weighted sum of losses (Prioritize Deepfake accuracy heavily)
            batch_loss = (0.2 * loss_emo) + (0.5 * loss_spoof) + (0.3 * loss_risk)
            
            # --- BACKWARD PASS ---
            batch_loss.backward()
            optimizer.step()
            
            total_loss += batch_loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} | Total Weighted Loss: {total_loss:.4f}")

    print("[Trainer] Late Fusion Network trained successfully! Weights are ready for API deployment.")

if __name__ == "__main__":
    train_model()
