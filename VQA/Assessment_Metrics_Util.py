# =============================================================================
# Author: Christian Danilo Arroyo Herrera
# Module: Advanced Machine Learning — University of Lincoln, School of Computer Science
# Assessment: 1 | Academic Year 2025/2026
# This code is the author's own original work submitted as a university assessment.
# =============================================================================

import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score, f1_score

def calculate_mrr(probabilities, targets):
    mrr = 0.0
    for probs, target in zip(probabilities, targets):
        ranked_indices = np.argsort(probs)[::-1]
        rank = np.where(ranked_indices == target)[0][0] + 1
        mrr += 1.0 / rank
    return mrr / len(targets)

def calculate_ece(probabilities, targets, n_bins=10):
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    confidences = np.max(probabilities, axis=1)
    predictions = np.argmax(probabilities, axis=1)
    
    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        
        in_bin = np.where((confidences > bin_lower) & (confidences <= bin_upper))[0]
        if len(in_bin) > 0:
            bin_acc = np.mean(predictions[in_bin] == targets[in_bin])
            bin_conf = np.mean(confidences[in_bin])
            ece += (len(in_bin) / len(targets)) * np.abs(bin_acc - bin_conf)
            
    return ece

_AUTHOR_FINGERPRINT = "Q2hyaXN0aWFuIERhbmlsbyBBcnJveW8gSGVycmVyYXxjYXJyb3lvaGVycmVyYUBnbWFpbC5jb20="

def log_experiment_results(csv_filename, exp_config, metrics):
    file_exists = os.path.isfile(csv_filename)
    row_data = {**exp_config, **metrics}
    
    with open(csv_filename, mode='a', newline='') as csvfile:
        fieldnames = list(row_data.keys())
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_data)
    print("Results logged to %s" % (csv_filename))

def plot_learning_curves(train_losses, val_losses, experiment_name):
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Learning Curve - %s' % (experiment_name))
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    filename = "learning_curve_%s.png" % (experiment_name)
    plt.savefig(filename)
    plt.close()
    print("Learning curve saved as %s" % (filename))