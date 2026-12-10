

# -*- coding: utf-8 -*-
"""
"""

import os
import torch
import pandas as pd
import numpy as np
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import csv

# Model definition
class HierarchicalClassifier(nn.Module):
    def __init__(self, num_labels_h3):
        super(HierarchicalClassifier, self).__init__()
        self.longformer = AutoModel.from_pretrained("yikuan8/Clinical-Longformer")
        self.dropout = nn.Dropout(0.1)
        self.fc_h1 = nn.Linear(self.longformer.config.hidden_size, 1)
        self.fc_h2 = nn.Linear(self.longformer.config.hidden_size, 1)
        self.fc_h3 = nn.Linear(self.longformer.config.hidden_size, num_labels_h3)

    def forward(self, input_ids, attention_mask):
        outputs = self.longformer(input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0, :]
        return self.fc_h1(self.dropout(pooled_output)), self.fc_h2(self.dropout(pooled_output)), self.fc_h3(self.dropout(pooled_output))

# Setup and load model
os.environ["CUDA_VISIBLE_DEVICES"] = "7"  # Adjust GPU as needed
num_labels_h3 = 22  # Determinants 111-132
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = HierarchicalClassifier(num_labels_h3)
checkpoint = torch.load('model_9_more_aga_BREAST_CANCER_V1_Clinical-Longformer.pth', map_location=device)
model.load_state_dict(checkpoint, strict=False)
model.to(device)
model.eval()
print(" Model loaded.")

tokenizer = AutoTokenizer.from_pretrained("yikuan8/Clinical-Longformer")

# Preprocessing
def clean_text(text):
    return text.replace('\n', ' ').replace('\r', ' ').strip()

def preprocess_texts(texts, tokenizer, max_length=512):
    input_ids, attention_masks = [], []
    for text in texts:
        inputs = tokenizer.encode_plus(
            text, None, add_special_tokens=True, max_length=max_length,
            padding='max_length', return_token_type_ids=True, truncation=True
        )
        input_ids.append(inputs['input_ids'])
        attention_masks.append(inputs['attention_mask'])
    return (
        torch.tensor(input_ids, dtype=torch.long),
        torch.tensor(attention_masks, dtype=torch.long)
    )

#  Prediction function
def predict_batch(texts, model, tokenizer, device):
    input_ids, attention_masks = preprocess_texts(texts, tokenizer)
    input_ids = input_ids.to(device)
    attention_masks = attention_masks.to(device)

    with torch.no_grad():
        logits_h1, logits_h2, logits_h3 = model(input_ids, attention_masks)
        probs_h1 = torch.sigmoid(logits_h1).cpu().numpy().flatten()
        probs_h2 = torch.sigmoid(logits_h2).cpu().numpy().flatten()
        probs_h3 = torch.sigmoid(logits_h3).cpu().numpy()
    return probs_h1, probs_h2, probs_h3

# Thresholding function
def apply_balanced_threshold(raw_scores, label_name):
    binary = (raw_scores > 0.5).astype(int)
    if len(np.unique(binary)) == 2:
        return binary
    else:
        q_thresh = np.quantile(raw_scores, 0.90 if np.mean(raw_scores) < 0.5 else 0.10)
        balanced = (raw_scores > q_thresh).astype(int)
        print(f" Adjusted threshold for {label_name} to ensure both classes")
        return balanced

# Load breast_7108.csv and process
input_csv = 'breast_7108.csv'
chunk_size = 7108  # Process all at once since file is small

texts_raw, h1_all, h2_all, h3_all = [], [], [], []

reader = pd.read_csv(input_csv, chunksize=chunk_size, quoting=csv.QUOTE_ALL, quotechar='"', encoding='utf-8', engine='python')

for i, chunk in enumerate(reader):
    if 'text' in chunk.columns:
        texts = chunk['text'].astype(str).apply(clean_text).tolist()
    else:
        raise ValueError(" No column named 'text' found in breast_7108.csv")

    for j in range(0, len(texts), 64):
        batch_texts = texts[j:j+64]
        batch_h1, batch_h2, batch_h3 = predict_batch(batch_texts, model, tokenizer, device)
        h1_all.extend(batch_h1)
        h2_all.extend(batch_h2)
        h3_all.extend(batch_h3)
        texts_raw.extend(batch_texts)

    print(f" Processed chunk #{i+1}")

# Convert to DataFrame
determinant_columns = [f'{i}' for i in range(111, 133)]
df_scores = pd.DataFrame(h3_all, columns=determinant_columns)
df_scores.insert(0, "text", texts_raw)

# Apply quantile thresholding for H1, H2, H3
final_preds = {
    "H1": apply_balanced_threshold(np.array(h1_all), "H1"),
    "H2": apply_balanced_threshold(np.array(h2_all), "H2")
}

for col in df_scores.columns[1:]:
    scores = df_scores[col].values
    binary = (scores > 0.5).astype(int)
    if len(np.unique(binary)) == 2:
        final_preds[col] = binary
    else:
        q_thresh = np.quantile(scores, 0.90 if np.mean(scores) < 0.5 else 0.10)
        binary = (scores > q_thresh).astype(int)
        final_preds[col] = binary
        print(f"Adjusted threshold for {col} to get both classes")

df_final = pd.DataFrame(final_preds)
df_final.insert(0, "text", df_scores['text'])

# Save predictions (FIXED: removed line_terminator)
df_final.to_csv(
    "final_balanced_predictions_7108_alltiers.csv",
    index=False,
    quoting=csv.QUOTE_MINIMAL,
    encoding='utf-8-sig'
)
print("\n Final predictions saved to: final_balanced_predictions_7108_alltiers.csv")