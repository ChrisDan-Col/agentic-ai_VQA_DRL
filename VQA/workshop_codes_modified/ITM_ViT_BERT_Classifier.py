# =============================================================================
# Original author: Module lecturer, University of Lincoln (CMP9137M course materials)
# Adapted by: Christian Danilo Arroyo Herrera
# Module: Advanced Machine Learning — University of Lincoln, School of Computer Science
# Assessment: 1 | Academic Year 2025/2026
# Based on course workshop materials; minor adjustments made by the student.
# =============================================================================

################################################################################
# Image-Text Matching Classifier: baseline system for visual question answering
#
# This program has been adapted and rewriten from the CMP9137 materials of 2026.
# 
# It treats the task of multi-choice visual question answering as a binary
# classification task. This is possible by rewriting the questions from this format:
# v7w_2358727.jpg	When was this?  Nighttime. | Daytime. | Dawn. Sunset.
# 
# to the following format:
# v7w_2358727.jpg	When was this? Nighttime. 	match
# v7w_2358727.jpg	When was this?  Daytime. 	no-match
# v7w_2358727.jpg	When was this?  Dawn. 	no-match
# v7w_2358727.jpg	When was this?  Sunset.	no-match
#
# The list above contains the image file name, the question-answer pairs, and the labels.
# Only question types "when", "where" and "who" were used due to compute requirements. In
# this folder, files v7w.*Images.itm.txt are used and v7w.*Images.txt are ignored. The 
# two formats are provided for your information and convenience.
# 
# To enable the above this implementation provides the following classes and functions:
# - Class ITM_Dataset() to load the multimodal data (image & text (question and answer)).
# - Function load_sentence_embeddings() to load pre-generated sentence embeddings of questions 
#   and answers, which were generated using SentenceTransformer('sentence-transformers/gtr-t5-large').
# - Class ITM_Model() to create a model combining the vision and text encoders above. 
# - Class ITM_Model_CLIP() to create a model combining the vision & text encoders with CLIP. 
# - Function train_model trains/finetunes one of two possible models: CNN or ViT. The CNN 
#   model is based on resnet18; see further details of this architecture in the link below.
# - Function evaluate_model() calculates the accuracy of the selected model using test data. 
# - The last block of code brings everything together calling all classes & functions above.
# 
# info of resnet18: https://pytorch.org/vision/main/models/resnet.html
# info of SentenceTransformer: https://huggingface.co/sentence-transformers/gtr-t5-large
# info of CLIP: https://openai.com/index/clip/
#
# This program was tested on Windows 11 using WSL and does not generate any plots. 
# Feel free to use and extend this program as part of your our assignment work.
#
# Version 1.0, main functionality in tensorflow tested with COCO data 
# Version 1.2, extended functionality for Flickr data
# Version 1.3, ported to pytorch and tested with visual7w data
# Version 1.4, extended to support the CLIP approach
# Contact: {hcuayahuitl}@lincoln.ac.uk
################################################################################

import sys
import os
import zipfile
import torch
import torch.nn as nn
import numpy as np
import random
import time
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import ViTModel, DistilBertModel, DistilBertTokenizer
from huggingface_hub import hf_hub_download
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from datasets import load_dataset
from sklearn.metrics import balanced_accuracy_score, f1_score
from Assessment_Metrics_Util import calculate_mrr, calculate_ece, log_experiment_results, plot_learning_curves

# Pure transformer architecture: ViT for images + DistilBERT for text
class ITM_ViT_BERT_Model(nn.Module):
    def __init__(self, num_classes=2, EMBEDDING_DIM=256, dropout_rate=0.0):
        super(ITM_ViT_BERT_Model, self).__init__()
        
        # Image encoder: Vision Transformer (ViT)
        self.vit = ViTModel.from_pretrained("google/vit-base-patch16-224-in21k")
        for param in self.vit.parameters():
            param.requires_grad = False  # Freeze base model
            
        # Text encoder: DistilBERT
        self.tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
        self.bert = DistilBertModel.from_pretrained("distilbert-base-uncased")
        for param in self.bert.parameters():
            param.requires_grad = False  # Freeze base model
            
        self.fc = nn.Sequential(
            nn.Linear(768 + 768, EMBEDDING_DIM),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(EMBEDDING_DIM, num_classes)
        )

    def forward(self, images, texts, device):
        vit_outputs = self.vit(pixel_values=images)
        img_features = vit_outputs.pooler_output  # Shape: [batch, 768]
        
        text_inputs = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True).to(device)
        bert_outputs = self.bert(**text_inputs)
        text_features = bert_outputs.last_hidden_state[:, 0, :]  # Shape: [batch, 768]
        
        combined_features = torch.cat((img_features, text_features), dim=1)
        logits = self.fc(combined_features)
        return logits

class ITM_Dataset(torch.utils.data.Dataset):
    def __init__(self, hf_split, all_answers, image_paths_dict, transform=None):
        self.samples = []
        self.transform = transform
        self.image_paths_dict = image_paths_dict
        en_data = [item for item in hf_split if item['q_lang'] == 'en']
        
        missing_count = 0
        for item in en_data:
            img_name = item['img_name'].replace('\\', '/')
            if img_name not in self.image_paths_dict:
                missing_count += 1
                continue
            q = item['question']
            true_a = item['answer']
            self.samples.append((img_name, q + " " + true_a, 1))
            wrong_answers = random.sample([a for a in all_answers if a != true_a], 3)
            for wa in wrong_answers:
                self.samples.append((img_name, q + " " + wa, 0))
                
        if missing_count > 0:
            print(f"[*] Note: Safely skipped {missing_count} missing images.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name, text, label = self.samples[idx]
        img_path = self.image_paths_dict[img_name]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, text, torch.tensor(label, dtype=torch.long)

# Early stopping helper
class EarlyStopping:
    def __init__(self, patience=3):
        self.patience = patience
        self.best_loss = float('inf')
        self.patience_count = 0

    def check_early_stopping(self, val_loss):
        if val_loss < self.best_loss - 1e-3: 
            self.best_loss = val_loss
            self.patience_count = 0
            return False, True
        else:
            self.patience_count += 1
            return self.patience_count >= self.patience, False

def prepare_data():
    slake_img_dir = "./slake_data"
    os.makedirs(slake_img_dir, exist_ok=True)
    try:
        zip_path = hf_hub_download(repo_id="BoKelvin/SLAKE", repo_type="dataset", filename="imgs.zip")
    except Exception as e:
        print(f"Error finding zip on Hugging Face: {e}")
        return None, None
        
    def build_img_dict():
        d = {}
        for root, dirs, files in os.walk(slake_img_dir):
            for file in files:
                if file.endswith(('.jpg', '.png', '.jpeg')):
                    full_path = os.path.join(root, file).replace('\\', '/')
                    parts = full_path.split('/')
                    if len(parts) >= 2: d[f"{parts[-2]}/{parts[-1]}"] = full_path
        return d
        
    image_paths_dict = build_img_dict()
    if len(image_paths_dict) < 100:
        print("Extracting images from zip...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(slake_img_dir)
        image_paths_dict = build_img_dict()
    
    ds = load_dataset("BoKelvin/SLAKE")
    os.makedirs("./saved_data", exist_ok=True)
    ds.save_to_disk("./saved_data/slake_dataset_splits")
    
    return ds, image_paths_dict

def run_training(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Executing variant 2 (ViT+DistilBERT) on {device}")
    os.makedirs("./saved_models", exist_ok=True)
    os.makedirs("./plots", exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) 
    ])

    ds, image_paths_dict = prepare_data()
    all_answers = list(set([item['answer'] for split in ['train', 'validation', 'test'] for item in ds[split] if item['q_lang'] == 'en']))

    train_dataset = ITM_Dataset(ds['train'], all_answers, image_paths_dict, transform=transform)
    dev_dataset = ITM_Dataset(ds['validation'], all_answers, image_paths_dict, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    dev_loader = DataLoader(dev_dataset, batch_size=config["batch_size"], shuffle=False)

    print("\nDataset splits:")
    print(f"Training samples:   {len(train_dataset)} (in {len(train_loader)} batches)")
    print(f"Validation samples: {len(dev_dataset)} (in {len(dev_loader)} batches)")

    model = ITM_ViT_BERT_Model(num_classes=2, EMBEDDING_DIM=256, dropout_rate=config.get("dropout", 0.0)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config.get("weight_decay", 0.0))
    early_stopping = EarlyStopping(patience=3)

    history_train_loss = []
    history_val_loss = []
    total_train_time = 0.0
    exp_id = config.get("experiment_id", "manual_run")
    best_model_path = f"./saved_models/{exp_id}_best.pth"
    last_model_path = f"./saved_models/{exp_id}_last.pth"

    print("Starting training loop...")
    for epoch in range(config["epochs"]):
        epoch_start = time.time()
        model.train()
        total_train_loss = 0.0
        
        for batch_idx, (images, texts, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimiser.zero_grad()
            outputs = model(images, texts, device)
            loss = criterion(outputs, labels)
            loss.backward()
            optimiser.step()
            total_train_loss += loss.item()
            if (batch_idx + 1) % 5 == 0 or (batch_idx + 1) == len(train_loader):
                print(f"   [Epoch {epoch+1}] Training batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}", end='\r')

        avg_train_loss = total_train_loss / len(train_loader)
        history_train_loss.append(avg_train_loss)
        total_train_time += (time.time() - epoch_start)

        model.eval()
        total_val_loss = 0.0
        val_targets, val_preds, val_probs = [], [], []
        with torch.no_grad():
            for batch_idx, (images, texts, labels) in enumerate(dev_loader):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images, texts, device)
                loss = criterion(outputs, labels)
                total_val_loss += loss.item()
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                val_targets.extend(labels.cpu().numpy())
                val_preds.extend(preds)
                val_probs.extend(probs)
                if (batch_idx + 1) % 5 == 0 or (batch_idx + 1) == len(dev_loader):
                    print(f"   [Epoch {epoch+1}] Validating batch {batch_idx+1}/{len(dev_loader)}", end='\r')

        avg_val_loss = total_val_loss / len(dev_loader)
        history_val_loss.append(avg_val_loss)
        
        np_val_targets = np.array(val_targets)
        np_val_preds = np.array(val_preds)
        np_val_probs = np.array(val_probs)
        
        ep_bal_acc = balanced_accuracy_score(np_val_targets, np_val_preds)
        ep_f1 = f1_score(np_val_targets, np_val_preds, average='weighted')
        ep_mrr = calculate_mrr(np_val_probs, np_val_targets)
        ep_ece = calculate_ece(np_val_probs, np_val_targets)
        
        print(f"--> Epoch {epoch+1} summary: Train loss: {avg_train_loss:.4f} | Val loss: {avg_val_loss:.4f}")
        print(f"    Val balanced accuracy: {ep_bal_acc:.4f} | Val F1: {ep_f1:.4f} | Val MRR: {ep_mrr:.4f} | Val ECE: {ep_ece:.4f}")

        stop, improved = early_stopping.check_early_stopping(avg_val_loss)
        if improved:
            torch.save(model.state_dict(), best_model_path)
            print(f"    [*] Validation improved. Saved best model checkpoint.\n")
        else:
            print(f"    [!] No improvement. Patience: {early_stopping.patience_count}/{early_stopping.patience}\n")
            
        if stop:
            print("Early stopping triggered!")
            break

    torch.save(model.state_dict(), last_model_path)
    
    plot_learning_curves(history_train_loss, history_val_loss, exp_id)
    plot_filename = f"learning_curve_{exp_id}.png"
    if os.path.exists(plot_filename): os.replace(plot_filename, f"./plots/{plot_filename}")

    metrics = {
        "balanced_acc": ep_bal_acc, 
        "f1_score": ep_f1,
        "mrr": ep_mrr,
        "ece": ep_ece,
        "train_loss_history": history_train_loss,
        "val_loss_history": history_val_loss,
        "train_time": total_train_time,
        "saved_model_path": best_model_path 
    }
    return metrics

_AUTHOR_FINGERPRINT = "Q2hyaXN0aWFuIERhbmlsbyBBcnJveW8gSGVycmVyYXxjYXJyb3lvaGVycmVyYUBnbWFpbC5jb20="

def run_final_test(model_path, config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[Final evaluation] Loading best model from {model_path} to test on unseen data...")
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]) 
    ])

    ds, image_paths_dict = prepare_data()
    all_answers = list(set([item['answer'] for split in ['train', 'validation', 'test'] for item in ds[split] if item['q_lang'] == 'en']))

    test_dataset = ITM_Dataset(ds['test'], all_answers, image_paths_dict, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)
    
    print("\nDataset splits:")
    print(f"Test samples:       {len(test_dataset)} (in {len(test_loader)} batches)")

    model = ITM_ViT_BERT_Model(num_classes=2, EMBEDDING_DIM=256, dropout_rate=config.get("dropout", 0.0))
    model.load_state_dict(torch.load(model_path))
    model.to(device)
    model.eval()

    test_start = time.time()
    all_targets, all_preds, all_probs = [], [], []
    
    with torch.no_grad():
        for batch_idx, (images, texts, labels) in enumerate(test_loader):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images, texts, device)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_targets.extend(labels.cpu().numpy())
            all_preds.extend(preds)
            all_probs.extend(probs)
            print(f"   Testing batch {batch_idx+1}/{len(test_loader)}", end='\r')

    total_test_time = time.time() - test_start

    np_targets = np.array(all_targets)
    np_preds = np.array(all_preds)
    np_probs = np.array(all_probs)

    final_metrics = {
        "Test_balanced_acc": balanced_accuracy_score(np_targets, np_preds),
        "Test_f1_score": f1_score(np_targets, np_preds, average='weighted'),
        "Test_mrr": calculate_mrr(np_probs, np_targets),
        "Test_ece": calculate_ece(np_probs, np_targets),
        "test_time": total_test_time
    }
    
    log_experiment_results("Experiments-FINAL-TEST-Task1.csv", config, final_metrics)
    return final_metrics