#!/usr/bin/env python3
"""
ABSA Model Training Script
Trains a new ABSA model on collected data and saves with metadata
"""

import os
import sys
import json
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import AutoTokenizer, AutoModel
from torch.utils.data import Dataset, DataLoader
import psycopg2

# Model definition (same as consumer)


class ABSAModel(nn.Module):
    def __init__(self, model_name, num_aspects, num_classes=3):
        super(ABSAModel, self).__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        self.classifiers = nn.ModuleList([
            nn.Linear(self.bert.config.hidden_size, num_classes)
            for _ in range(num_aspects)
        ])

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.pooler_output
        pooled = self.dropout(pooled)
        logits = [classifier(pooled) for classifier in self.classifiers]
        return logits


class ABSADataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=64):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        labels = torch.tensor([self.labels[idx][i]
                              for i in range(len(self.labels[idx]))])

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': labels
        }


def load_training_data():
    """Load training data from PostgreSQL"""
    print("📚 Loading training data from PostgreSQL...")

    conn = psycopg2.connect(
        host="postgres",
        database="airflow",
        user="airflow",
        password="airflow"
    )

    # Load labeled data (you should have a training table)
    # For demo, we'll use absa_results as pseudo-training data
    query = """
        SELECT reviewtext, price, shipping, outlook, quality, 
               size, shop_service, general, others
        FROM absa_results
        WHERE reviewtext IS NOT NULL
        LIMIT 1000
    """

    df = pd.read_sql(query, conn)
    conn.close()

    if len(df) == 0:
        raise ValueError("No training data available!")

    print(f"✅ Loaded {len(df)} training samples")
    return df


def prepare_labels(df, aspects):
    """Convert sentiment labels to integers"""
    label_map = {'POS': 2, 'NEU': 1, 'NEG': 0}

    labels = []
    for _, row in df.iterrows():
        row_labels = []
        for aspect in aspects:
            label = row[aspect.lower()]
            if label in label_map:
                row_labels.append(label_map[label])
            else:
                row_labels.append(1)  # Default to NEU
        labels.append(row_labels)

    return labels


def train_model(model, train_loader, val_loader, device, epochs=3):
    """Train ABSA model"""
    print(f"🏋️ Training model for {epochs} epochs...")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)

    best_val_loss = float('inf')
    best_model_state = None

    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)

            loss = sum([criterion(logits[i], labels[:, i])
                       for i in range(len(logits))])
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)

                logits = model(input_ids, attention_mask)
                loss = sum([criterion(logits[i], labels[:, i])
                           for i in range(len(logits))])
                val_loss += loss.item()

        train_loss /= len(train_loader)
        val_loss /= len(val_loader)

        print(
            f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()

    # Restore best model
    model.load_state_dict(best_model_state)
    return model, best_val_loss


def evaluate_model(model, test_loader, device, aspects):
    """Evaluate model performance"""
    print("📊 Evaluating model...")

    model.eval()
    all_preds = [[] for _ in range(len(aspects))]
    all_labels = [[] for _ in range(len(aspects))]

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels']

            logits = model(input_ids, attention_mask)

            for i in range(len(aspects)):
                preds = torch.argmax(logits[i], dim=1).cpu().numpy()
                all_preds[i].extend(preds)
                all_labels[i].extend(labels[:, i].numpy())

    # Calculate metrics
    metrics = {}
    overall_acc = []
    overall_f1 = []

    for i, aspect in enumerate(aspects):
        acc = accuracy_score(all_labels[i], all_preds[i])
        f1 = f1_score(all_labels[i], all_preds[i],
                      average='weighted', zero_division=0)
        metrics[aspect] = {'accuracy': acc, 'f1_score': f1}
        overall_acc.append(acc)
        overall_f1.append(f1)
        print(f"  {aspect}: Acc={acc:.4f}, F1={f1:.4f}")

    metrics['overall'] = {
        'accuracy': np.mean(overall_acc),
        'f1_score': np.mean(overall_f1)
    }

    print(
        f"\n📈 Overall: Acc={metrics['overall']['accuracy']:.4f}, F1={metrics['overall']['f1_score']:.4f}")

    return metrics


def main():
    # Configuration
    MODEL_NAME = "xlm-roberta-base"
    ASPECTS = ["Price", "Shipping", "Outlook", "Quality",
               "Size", "Shop_Service", "General", "Others"]
    MAX_LEN = 64
    BATCH_SIZE = 16
    EPOCHS = 3
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    NEW_MODEL_PATH = "/opt/airflow/models/absa_model_new.pt"
    METRICS_PATH = "/opt/airflow/models/absa_model_new_metrics.json"

    print(f"🚀 Starting ABSA Model Training")
    print(f"📱 Device: {DEVICE}")
    print(f"🎯 Aspects: {ASPECTS}")

    # Load data
    df = load_training_data()

    # Prepare labels
    labels = prepare_labels(df, ASPECTS)

    # Split data
    texts = df['reviewtext'].values
    train_texts, temp_texts, train_labels, temp_labels = train_test_split(
        texts, labels, test_size=0.3, random_state=42
    )
    val_texts, test_texts, val_labels, test_labels = train_test_split(
        temp_texts, temp_labels, test_size=0.5, random_state=42
    )

    print(
        f"📊 Data split: Train={len(train_texts)}, Val={len(val_texts)}, Test={len(test_texts)}")

    # Load tokenizer
    print("🔤 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, cache_dir="/opt/airflow/hf_cache")

    # Create datasets
    train_dataset = ABSADataset(train_texts, train_labels, tokenizer, MAX_LEN)
    val_dataset = ABSADataset(val_texts, val_labels, tokenizer, MAX_LEN)
    test_dataset = ABSADataset(test_texts, test_labels, tokenizer, MAX_LEN)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    # Initialize model
    print("🏗️ Initializing model...")
    model = ABSAModel(MODEL_NAME, len(ASPECTS))
    model.to(DEVICE)

    # Train
    model, val_loss = train_model(
        model, train_loader, val_loader, DEVICE, EPOCHS)

    # Evaluate on test set
    metrics = evaluate_model(model, test_loader, DEVICE, ASPECTS)

    # Add metadata
    metrics['trained_at'] = datetime.now().isoformat()
    metrics['model_name'] = MODEL_NAME
    metrics['epochs'] = EPOCHS
    metrics['val_loss'] = val_loss
    metrics['num_samples'] = len(df)

    # Save model
    print(f"💾 Saving model to {NEW_MODEL_PATH}")
    torch.save(model.state_dict(), NEW_MODEL_PATH)

    # Save metrics
    print(f"📝 Saving metrics to {METRICS_PATH}")
    with open(METRICS_PATH, 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"\n✅ Training completed successfully!")
    print(f"📊 Final Metrics:")
    print(f"   Accuracy: {metrics['overall']['accuracy']:.4f}")
    print(f"   F1-Score: {metrics['overall']['f1_score']:.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
