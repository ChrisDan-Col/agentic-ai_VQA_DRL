# Agentic Machine Learning for Visual Question Answering and Deep Reinforcement Learning

This project implements two agentic machine learning systems developed for MSc assessment work in Advanced Machine Learning.

## Agentic Visual Question Answering (VQA)

An LLM-driven agent (Llama-3.2-1B) that autonomously experiments with three vision-language classifiers to solve multi-choice Visual Question Answering on the **SLAKE medical imaging dataset**. The agent monitors training metrics (accuracy, loss, overfitting indicators) from previous runs and automatically decides the next hyperparameter configuration (learning rate, batch size, dropout, weight decay) without human intervention.

Three ITM (Image-Text Matching) classifiers are used as experimental subjects:
- **CNN + CLIP** — visual features via CLIP image encoder, text via CLIP text encoder
- **ViT + BERT** — patch-based vision transformer combined with BERT for text
- **ViLT** — end-to-end vision-and-language transformer (no separate encoders)

The agent produces structured experiment logs (`Experiments-FINAL-TEST-Task1.csv`, `Experiments-VALIDATION-History.csv`) tracking the full optimisation trajectory across all configurations tried.

## Agentic Deep Reinforcement Learning (DRL)

An agentic framework for automatically optimising DRL agents in continuous control environments (MuJoCo locomotion tasks via Gymnasium). The agent selects algorithms (SAC, TD3, PPO), network architectures, and training hyperparameters based on reward history. A final best-configuration training script (`Final_model_Train.py`) re-trains the winning agent from scratch.

## Data

- **SLAKE dataset** — medical VQA dataset with paired images and question-answer sets (downloaded at runtime via Hugging Face Hub)
- **Experiment CSVs** — logged outputs from Task 1 hyperparameter search iterations included in `Task_1/`
- **MuJoCo environments** — simulated physics environments loaded via Gymnasium (no external dataset)

## Libraries

`torch`, `transformers` (Hugging Face), `stable-baselines3`, `sklearn`, `pandas`, `numpy`

---

**Module:** Advanced Machine Learning (CMP9137M) — University of Lincoln, School of Computer Science  
**Submitted as:** Assessment 1 | Academic Year 2025/2026
