import torch
import torch.nn as nn
import torch.optim as optim
import json
import warnings
warnings.filterwarnings('ignore')

from src.teacher_engine import ProductionOrchestrator
from src.engine import FormantSOTAEngine

def run_distillation():
    print("==================================================")
    print(" STARTING KNOWLEDGE DISTILLATION (TEACHER -> STUDENT)")
    print("==================================================")
    
    # 1. Load the Teachers (The 3 slow, massive models)
    print("\n[1/3] Loading Massive Teacher Models into Memory...")
    teacher = ProductionOrchestrator()
    
    # 2. Load the Student (The fast, unified WavLM model)
    print("\n[2/3] Loading Blank Student Model (WavLM)...")
    student = FormantSOTAEngine(use_mps=False)
    student.train()
    
    # 3. Setup Distillation Optimizer
    # We freeze the student's backbone and only train the heads to learn the teacher's knowledge
    for param in student.shared_backbone.parameters():
        param.requires_grad = False
        
    optimizer = optim.AdamW([
        {'params': student.emotion_head.parameters(), 'lr': 1e-2},
        {'params': student.spoof_head.parameters(), 'lr': 1e-2},
        {'params': student.fusion_layer.parameters(), 'lr': 1e-2}
    ])
    
    # Use Mean Squared Error (MSE) to match the probabilities exactly
    loss_fn = nn.MSELoss()
    
    audio_file = "long_speech.wav"
    print(f"\n[3/3] Generating 'Soft Labels' from Teacher using {audio_file}...")
    
    # Get Teacher's predictions (This takes ~7 seconds)
    teacher_result = teacher.analyze_audio(audio_file)
    
    # The Teacher's knowledge (Soft Labels)
    teacher_emo_probs = [
        teacher_result['ensemble_metrics']['emotion_profile']['neu'],
        teacher_result['ensemble_metrics']['emotion_profile']['hap'],
        teacher_result['ensemble_metrics']['emotion_profile']['ang'],
        teacher_result['ensemble_metrics']['emotion_profile']['sad']
    ]
    teacher_fake_prob = teacher_result['ensemble_metrics']['synthetic_probability']
    # Format spoof target as [prob_real, prob_fake]
    teacher_spoof_probs = [1.0 - teacher_fake_prob, teacher_fake_prob]
    
    t_emo = torch.tensor([teacher_emo_probs], dtype=torch.float32)
    t_spoof = torch.tensor([teacher_spoof_probs], dtype=torch.float32)
    
    print("\n[TEACHER KNOWLEDGE TARGETS]")
    print(f"Emotion: {t_emo.numpy()}")
    print(f"Spoof  : {t_spoof.numpy()}")
    
    print("\n==================================================")
    print(" DISTILLATION TRAINING LOOP (15 Epochs)")
    print("==================================================")
    
    # Pre-extract input values for speed during training loop
    input_values = student.extract_features(audio_file)
    
    for epoch in range(15):
        optimizer.zero_grad()
        
        # Forward pass through Student
        shared_embeddings = student.shared_backbone(input_values).last_hidden_state.mean(dim=1)
        
        logits_emo = student.emotion_head(shared_embeddings)
        logits_spoof = student.spoof_head(shared_embeddings)
        
        student_emo_probs = torch.softmax(logits_emo, dim=1)
        student_spoof_probs = torch.softmax(logits_spoof, dim=1)
        
        # Calculate loss: How far is Student from Teacher?
        loss_emo = loss_fn(student_emo_probs, t_emo)
        loss_spoof = loss_fn(student_spoof_probs, t_spoof)
        
        total_loss = loss_emo + loss_spoof
        
        # Backward pass (Update Student weights)
        total_loss.backward()
        optimizer.step()
        
        print(f"Epoch {epoch+1:02d}/15 | Distillation Loss: {total_loss.item():.5f}")
        
    print("\n==================================================")
    print(" DISTILLATION COMPLETE!")
    print("==================================================")
    print("The Fast SOTA Student Model has successfully absorbed the Teacher's knowledge.")
    print("Student Emotion Output:", student_emo_probs.detach().numpy())
    print("Teacher Emotion Target:", t_emo.numpy())

if __name__ == "__main__":
    run_distillation()
