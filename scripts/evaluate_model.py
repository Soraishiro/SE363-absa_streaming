#!/usr/bin/env python3
"""
Model Evaluation and Comparison Script
Compares new model with current production model
"""

import os
import sys
import json
import torch


def load_metrics(path):
    """Load metrics from JSON file"""
    if not os.path.exists(path):
        return None

    with open(path, 'r') as f:
        return json.load(f)


def compare_models():
    """Compare new model with current production model"""

    NEW_METRICS_PATH = "/opt/airflow/models/absa_model_new_metrics.json"
    CURRENT_METRICS_PATH = "/opt/airflow/models/absa_model_current_metrics.json"

    print("🔍 Comparing models...")

    # Load metrics
    new_metrics = load_metrics(NEW_METRICS_PATH)
    current_metrics = load_metrics(CURRENT_METRICS_PATH)

    if new_metrics is None:
        print("❌ New model metrics not found!")
        return False

    if current_metrics is None:
        print("ℹ️ No current model found. New model will be promoted.")
        return True

    # Compare metrics
    new_f1 = new_metrics['overall']['f1_score']
    current_f1 = current_metrics['overall']['f1_score']

    new_acc = new_metrics['overall']['accuracy']
    current_acc = current_metrics['overall']['accuracy']

    print(f"\n📊 Model Comparison:")
    print(f"   Current Model:")
    print(f"     - F1-Score: {current_f1:.4f}")
    print(f"     - Accuracy: {current_acc:.4f}")
    print(f"     - Trained: {current_metrics.get('trained_at', 'Unknown')}")
    print(f"   New Model:")
    print(f"     - F1-Score: {new_f1:.4f}")
    print(f"     - Accuracy: {new_acc:.4f}")
    print(f"     - Trained: {new_metrics.get('trained_at', 'Unknown')}")

    # Decision: Promote if F1-score improved by at least 0.5% OR accuracy improved by 1%
    f1_improvement = new_f1 - current_f1
    acc_improvement = new_acc - current_acc

    print(f"\n📈 Improvements:")
    print(f"   - F1-Score: {f1_improvement:+.4f} ({f1_improvement*100:+.2f}%)")
    print(
        f"   - Accuracy: {acc_improvement:+.4f} ({acc_improvement*100:+.2f}%)")

    # Promotion criteria
    should_promote = (f1_improvement > 0.005) or (acc_improvement > 0.01)

    if should_promote:
        print(f"\n✅ New model is BETTER! Will promote to production.")
    else:
        print(f"\n⚠️ New model is NOT better. Keeping current model.")

    return should_promote


if __name__ == "__main__":
    result = compare_models()
    sys.exit(0 if result else 1)
