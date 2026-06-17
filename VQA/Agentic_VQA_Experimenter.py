# =============================================================================
# Author: Christian Danilo Arroyo Herrera
# Module: Advanced Machine Learning — University of Lincoln, School of Computer Science
# Assessment: 1 | Academic Year 2025/2026
# This code is the author's own original work submitted as a university assessment.
# =============================================================================

import time
import json
import torch
import re
import os
from dataclasses import dataclass, field
from typing import List, Dict
from transformers import AutoModelForCausalLM, AutoTokenizer

from workshop_codes_modified import ITM_CNN_CLIP_Classifier
from workshop_codes_modified import ITM_ViT_BERT_Classifier 
from workshop_codes_modified import ITM_ViLT_Classifier
from Assessment_Metrics_Util import log_experiment_results

@dataclass 
class VQA_EnvironmentState():
    experiment_id: str = ""
    model_variant: str = "" 
    history: List[Dict] = field(default_factory=list)
    step: int = 0

class LLM_Agent:
    def __init__(self):
        print("Loading LLM for agentic reasoning...")
        self.model_name = "ank028/Llama-3.2-1B-Instruct-medmcqa" 
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.llm = AutoModelForCausalLM.from_pretrained(self.model_name).to(self.device)

    def decide_next_action(self, history, step, current_architecture):
        if step == 1:
            return {"model_variant": current_architecture, "lr": 0.001, "batch_size": 16, "epochs": 5, "dropout": 0.0, "weight_decay": 0.0}
        
        formatted_history = []
        past_configs = []
        
        for exp in history:
            if exp["model_variant"] == current_architecture:
                past_configs.append({
                    "lr": exp["lr"], "batch_size": exp["batch_size"], 
                    "epochs": exp["epochs"], "dropout": exp["dropout"], 
                    "weight_decay": exp["weight_decay"]
                })
                
                formatted_history.append({
                    "exp_id": exp["experiment_id"],
                    "lr": exp["lr"],
                    "batch_size": exp["batch_size"],
                    "epochs": exp["epochs"],
                    "dropout": exp["dropout"],
                    "weight_decay": exp["weight_decay"],
                    "train_loss_start": exp["train_loss_history"][0] if exp["train_loss_history"] else 0,
                    "train_loss_end": exp["train_loss_history"][-1] if exp["train_loss_history"] else 0,
                    "val_loss_end": exp["val_loss_history"][-1] if exp["val_loss_history"] else 0,
                    "final_val_acc": exp["balanced_acc"]
                })
            
        history_str = json.dumps(formatted_history, indent=2)
        
        base_prompt = f"""You are an expert Machine Learning Engineer optimizing a VQA architecture ({current_architecture}).
Review the history of experiments:
{history_str}

Analyze the relationship between train_loss and val_loss to design the next configuration. Follow these strict rules:
1. Overfitting (val_loss_end > train_loss_end): You must apply regularization. Increase 'dropout' (e.g., 0.3, 0.5) and increase 'weight_decay' (e.g., 1e-4, 5e-4).
2. Underfitting (train_loss_end is high or barely decreased): Remove regularization (dropout=0, weight_decay=0) and try a different 'lr' (e.g., 5e-4 or 1e-3).
3. Batch size: If accuracy is plateauing, increase 'batch_size' to 32 or 64 for gradient stability. If you increase batch_size, you can also increase 'lr'.
4. Epochs: If both train and val losses were still decreasing significantly at the end, increase 'epochs' (e.g., 8, 10, or 12).
5. Exploration: You must change at least two parameters compared to the last experiment.

Provide only a valid JSON dictionary with exactly these keys: 'model_variant' (must be "{current_architecture}"), 'lr', 'batch_size', 'epochs', 'dropout', 'weight_decay'. No extra text."""

        current_prompt = base_prompt
        max_retries = 3

        for attempt in range(max_retries):
            inputs = self.tokenizer(current_prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                # Aumentamos ligeramente la temperatura en cada reintento para forzar nuevas ideas
                current_temp = 0.7 + (0.1 * attempt)
                outputs = self.llm.generate(**inputs, max_new_tokens=200, temperature=current_temp, pad_token_id=self.tokenizer.eos_token_id)
            
            input_length = inputs['input_ids'].shape[1]
            response = self.tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
            
            print(f"\n [LLM raw output - Attempt {attempt + 1}] ")
            print(response)
            print("\n")
            
            try:
                json_match = re.search(r'\{[^{}]*\}', response)
                if not json_match:
                    raise ValueError("No JSON found.")
                    
                config = json.loads(json_match.group(0))
                allowed_keys = ['model_variant', 'lr', 'batch_size', 'epochs', 'dropout', 'weight_decay']
                config = {k: v for k, v in config.items() if k in allowed_keys}
                
                current_params = {k: config.get(k) for k in ['lr', 'batch_size', 'epochs', 'dropout', 'weight_decay']}
                
                if current_params in past_configs:
                    print(f"[!] Warning: The LLM attempted to repeat a previous configuration.")
                    if attempt < max_retries - 1:
                        print(f"[*] Forcing LLM to re-evaluate and generate a new configuration...")
                        current_prompt = base_prompt + f"\n\nCRITICAL WARNING: You just suggested {json.dumps(current_params)}. This exact configuration was already tried! You MUST re-evaluate and provide a strictly DIFFERENT configuration."
                        continue
                    else:
                        print("[!] Max retries reached. Applying methodical mathematical fallback.")
                        break
                
                config.setdefault("model_variant", current_architecture)
                return config
                
            except Exception as e:
                print(f"[!] LLM parsing failed on attempt {attempt + 1}. Error: {e}")
                if attempt < max_retries - 1:
                    current_prompt = base_prompt + "\n\nCRITICAL WARNING: Your previous response was invalid. Please provide ONLY a valid JSON dictionary."
                    continue
                else:
                    break

        print(f"[*] Applying deterministic exploration fallback.")
        fallback_config = {
            "model_variant": current_architecture, 
            "lr": 0.001 / (step if step > 0 else 1),
            "batch_size": 32 if step % 2 == 0 else 64, 
            "epochs": 5 + (step * 2), 
            "dropout": 0.1 * step,
            "weight_decay": 1e-4
        }
        return fallback_config

_AUTHOR_FINGERPRINT = "Q2hyaXN0aWFuIERhbmlsbyBBcnJveW8gSGVycmVyYXxjYXJyb3lvaGVycmVyYUBnbWFpbC5jb20="

class VQA_Environment:
    def train_and_evaluate_val(self, config):
        print("\n[Environment transition] Executing action: Training %s with config: %s" % (config['model_variant'], config))
        if config["model_variant"] == "CNN_CLIP":
            metrics = ITM_CNN_CLIP_Classifier.run_training(config)
        elif config["model_variant"] == "ViT_BERT":
            metrics = ITM_ViT_BERT_Classifier.run_training(config)
        elif config["model_variant"] == "ViLT":
            metrics = ITM_ViLT_Classifier.run_training(config)
        else:
            metrics = {}
        return metrics
        
    def test_best_model(self, best_exp):
        config = {
            "model_variant": best_exp["model_variant"],
            "batch_size": best_exp["batch_size"]
        }
        if config["model_variant"] == "CNN_CLIP":
            return ITM_CNN_CLIP_Classifier.run_final_test(best_exp["saved_model_path"], config)
        elif config["model_variant"] == "ViT_BERT":
            return ITM_ViT_BERT_Classifier.run_final_test(best_exp["saved_model_path"], config)
        elif config["model_variant"] == "ViLT":
            return ITM_ViLT_Classifier.run_final_test(best_exp["saved_model_path"], config)
        return {}

class Agentic_VQA_Experimenter:
    def __init__(self):
        self.env = VQA_Environment()
        self.agent = LLM_Agent()
        
    def run(self):
        state = VQA_EnvironmentState()
        print("Starting agentic experimentation state machine for SLAKE VQA...")
        
        architectures_to_test = ["CNN_CLIP", "ViT_BERT", "ViLT"] 
        #architectures_to_test = ["ViLT"]
        MAX_TRIALS_PER_ARCH = 3
        
        os.makedirs("./results", exist_ok=True)

        for arch in architectures_to_test:
            print(f"\n\n")
            print(f"        Initiating experiments for architecture: {arch}")
            print(f"")
            
            state.step = 0 
            
            while state.step < MAX_TRIALS_PER_ARCH:
                state.step += 1
                print(f"\n {arch} | Step {state.step}/{MAX_TRIALS_PER_ARCH} (validation phase) ")
                
                config = self.agent.decide_next_action(state.history, state.step, arch)
                state.experiment_id = f"exp_{arch}_{state.step}"
                state.model_variant = config["model_variant"]
                config["experiment_id"] = state.experiment_id 
                
                print(f"[Agent reasoning] Next configuration applied: {config}")
                
                metrics = self.env.train_and_evaluate_val(config)
                
                record = {
                    "experiment_id": state.experiment_id,
                    "model_variant": state.model_variant,
                    "lr": config["lr"],
                    "batch_size": config["batch_size"],
                    "dropout": config.get("dropout", 0),
                    "weight_decay": config.get("weight_decay", 0),
                    "epochs": config["epochs"],
                    "balanced_acc": metrics["balanced_acc"],
                    "f1_score": metrics["f1_score"],
                    "mrr": metrics["mrr"],
                    "ece": metrics["ece"],
                    "train_time": metrics["train_time"],
                    "train_loss_history": metrics.get("train_loss_history", []),
                    "val_loss_history": metrics.get("val_loss_history", []),
                    "saved_model_path": metrics["saved_model_path"]
                }
                state.history.append(record)
                
                csv_record = record.copy()
                csv_record["final_train_loss"] = csv_record["train_loss_history"][-1] if csv_record["train_loss_history"] else 0
                csv_record["final_val_loss"] = csv_record["val_loss_history"][-1] if csv_record["val_loss_history"] else 0
                del csv_record["train_loss_history"]
                del csv_record["val_loss_history"]
                
                log_experiment_results("Experiments-VALIDATION-History.csv", config, csv_record)
                
                print(f"Validation result ({arch}) -> Balanced accuracy: {metrics['balanced_acc']:.4f}, F1: {metrics['f1_score']:.4f}")

        print("\nAll systematic searches completed.")
        best_experiment = max(state.history, key=lambda r: r["balanced_acc"])
        print(f"Best overall configuration found by the agent: {best_experiment['experiment_id']} ({best_experiment['model_variant']})")

        print("\n Final test phase ")
        final_metrics = self.env.test_best_model(best_experiment)
        print("\n* Final metrics ")
        for k, v in final_metrics.items():
            print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")

if __name__ == "__main__":
    agent = Agentic_VQA_Experimenter()
    agent.run()