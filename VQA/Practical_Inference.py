# =============================================================================
# Author: Christian Danilo Arroyo Herrera
# Module: Advanced Machine Learning — University of Lincoln, School of Computer Science
# Assessment: 1 | Academic Year 2025/2026
# This code is the author's own original work submitted as a university assessment.
# =============================================================================

import os
os.environ["HF_HUB_OFFLINE"] = "1"

import torch
import random
from torchvision import transforms
from datasets import load_from_disk
from PIL import Image

from workshop_codes_modified.ITM_CNN_CLIP_Classifier import ITM_CNN_CLIP_Model
from workshop_codes_modified.ITM_ViT_BERT_Classifier import ITM_ViT_BERT_Model
from workshop_codes_modified.ITM_ViLT_Classifier import ITM_ViLT_Model

def run_practical_inference(model_path, image_name, question_text, candidate_answers, architecture="CNN_CLIP"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Practical inference] Loading VQA model ({architecture}) from {model_path}...")
    
    if architecture == "CNN_CLIP":
        model = ITM_CNN_CLIP_Model(num_classes=2, EMBEDDING_DIM=256)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    elif architecture == "ViT_BERT":
        model = ITM_ViT_BERT_Model(num_classes=2, EMBEDDING_DIM=256)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    elif architecture == "ViLT":
        model = ITM_ViLT_Model(num_classes=2, EMBEDDING_DIM=256)
        transform = transforms.Compose([
            transforms.Resize((384, 384)), # Resolución más alta exigida por ViLT
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    else:
        print(f"Error: Unknown architecture '{architecture}'")
        return

    model.load_state_dict(torch.load(model_path))
    model.to(device)
    model.eval()
    
    img_path = None
    for root, dirs, files in os.walk("./slake_data"):
        for file in files:
            if image_name in os.path.join(root, file).replace('\\', '/'):
                img_path = os.path.join(root, file)
                break
        if img_path: break

    if not img_path:
        print(f"Error: Could not find image {image_name} in ./slake_data")
        return
        
    img = Image.open(img_path).convert("RGB")
    img_tensor = transform(img).unsqueeze(0).to(device)

    print(f"\nAnalyzing image: {image_name}")
    print(f"Question: {question_text}")
    print("Evaluating candidate answers...")

    best_answer = None
    highest_score = -float('inf')

    with torch.no_grad():
        for candidate in candidate_answers:
            text_input = question_text + " " + candidate
            output = model(img_tensor, [text_input], device)
            
            match_score = output[0][1].item() 
            print(f" - Candidate: '{candidate}' | Confidence score: {match_score:.4f}")
            
            if match_score > highest_score:
                highest_score = match_score
                best_answer = candidate

    print("\n")
    print(f"AI prediction: The correct answer is '{best_answer}'")
    print("\n")

_AUTHOR_FINGERPRINT = "Q2hyaXN0aWFuIERhbmlsbyBBcnJveW8gSGVycmVyYXxjYXJyb3lvaGVycmVyYUBnbWFpbC5jb20="

if __name__ == "__main__":
    TARGET_ARCHITECTURE = "CNN_CLIP" 
    BEST_MODEL_FILE = "./saved_models/exp_CNN_CLIP_3_best.pth" # Ajustar a tu mejor corrida
    
    if not os.path.exists("./saved_data/slake_dataset_splits"):
        print("Dataset not found locally. Please run the training agent first.")
    else:
        ds = load_from_disk("./saved_data/slake_dataset_splits")
        test_data = [item for item in ds['test'] if item['q_lang'] == 'en']
        
        sample = random.choice(test_data)
        all_possible_answers = list(set([item['answer'] for split in ['train', 'validation', 'test'] for item in ds[split] if item['q_lang'] == 'en']))
        
        candidates = [sample['answer']] + random.sample([a for a in all_possible_answers if a != sample['answer']], 4)
        random.shuffle(candidates)
        
        run_practical_inference(
            model_path=BEST_MODEL_FILE,
            image_name=sample['img_name'],
            question_text=sample['question'],
            candidate_answers=candidates,
            architecture=TARGET_ARCHITECTURE 
        )