
import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# -------------------- 1. Define Model Architecture --------------------
class HierarchicalClassifier(nn.Module):
    def __init__(self, num_labels_h3):
        super(HierarchicalClassifier, self).__init__()
        self.longformer = AutoModel.from_pretrained("yikuan8/Clinical-Longformer")
        self.dropout = nn.Dropout(0.2)
        self.fc_h1 = nn.Linear(self.longformer.config.hidden_size, 1)
        self.fc_h2 = nn.Linear(self.longformer.config.hidden_size, 1)
        self.fc_h3 = nn.Linear(self.longformer.config.hidden_size, num_labels_h3)

    def forward(self, input_ids, attention_mask):
        outputs = self.longformer(input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0, :]
        logits_h1 = self.fc_h1(self.dropout(pooled_output))
        logits_h2 = self.fc_h2(self.dropout(pooled_output))
        logits_h3 = self.fc_h3(self.dropout(pooled_output))
        return logits_h1, logits_h2, logits_h3

# -------------------- 2. Dataset Class --------------------
class TextDataset(Dataset):
    def __init__(self, texts, labels_h1, labels_h2, labels_h3, tokenizer, max_length=512):
        self.texts = texts
        self.labels_h1 = labels_h1
        self.labels_h2 = np.array(labels_h2).reshape(-1, 1)
        self.labels_h3 = labels_h3
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        inputs = self.tokenizer.encode_plus(
            text,
            None,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            return_token_type_ids=False,
            truncation=True
        )
        return {
            'ids': torch.tensor(inputs['input_ids'], dtype=torch.long),
            'mask': torch.tensor(inputs['attention_mask'], dtype=torch.long),
            'labels_h1': torch.tensor(self.labels_h1[idx], dtype=torch.float).unsqueeze(-1),
            'labels_h2': torch.tensor(self.labels_h2[idx], dtype=torch.float),
            'labels_h3': torch.tensor(self.labels_h3[idx], dtype=torch.float),
        }

# -------------------- 3. Evaluation Function (Revised) --------------------
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss_h1, total_loss_h2, total_loss_h3 = 0.0, 0.0, 0.0
    all_preds_h1, all_preds_h2, all_preds_h3 = [], [], []
    all_labels_h1, all_labels_h2, all_labels_h3 = [], [], []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['ids'].to(device)
            attention_mask = batch['mask'].to(device)
            labels_h1 = batch['labels_h1'].to(device)
            labels_h2 = batch['labels_h2'].to(device)
            labels_h3 = batch['labels_h3'].to(device)

            logits_h1, logits_h2, logits_h3 = model(input_ids, attention_mask)

            loss_h1 = criterion(logits_h1, labels_h1)
            loss_h2 = criterion(logits_h2, labels_h2)
            loss_h3 = criterion(logits_h3, labels_h3)
            total_loss_h1 += loss_h1.item()
            total_loss_h2 += loss_h2.item()
            total_loss_h3 += loss_h3.item()

            preds_h1 = torch.sigmoid(logits_h1).cpu().numpy()
            preds_h2 = torch.sigmoid(logits_h2).cpu().numpy()
            preds_h3 = torch.sigmoid(logits_h3).cpu().numpy()

            all_preds_h1.extend(preds_h1)
            all_preds_h2.extend(preds_h2)
            all_preds_h3.extend(preds_h3)

            all_labels_h1.extend(labels_h1.cpu().numpy())
            all_labels_h2.extend(labels_h2.cpu().numpy())
            all_labels_h3.extend(labels_h3.cpu().numpy())

    avg_loss_h1 = total_loss_h1 / len(dataloader)
    avg_loss_h2 = total_loss_h2 / len(dataloader)
    avg_loss_h3 = total_loss_h3 / len(dataloader)

    return (avg_loss_h1, avg_loss_h2, avg_loss_h3,
            all_preds_h1, all_preds_h2, all_preds_h3,
            all_labels_h1, all_labels_h2, all_labels_h3)

# -------------------- 4. Custom H3 Metrics --------------------
def custom_accuracy(y_true, y_pred):
    correct_labels = np.sum(np.equal(y_true, y_pred), axis=1)
    total_labels = y_true.shape[1]
    sample_accuracy = np.mean(correct_labels / total_labels)
    return sample_accuracy

def custom_precision_recall_f1(y_true, y_pred):
    sample_precisions, sample_recalls = [], []
    for true_row, pred_row in zip(y_true, y_pred):
        tp = np.sum((true_row == 1) & (pred_row == 1))
        fp = np.sum((true_row == 0) & (pred_row == 1))
        fn = np.sum((true_row == 1) & (pred_row == 0))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        sample_precisions.append(prec)
        sample_recalls.append(rec)

    avg_precision = np.mean(sample_precisions)
    avg_recall = np.mean(sample_recalls)
    avg_f1 = 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall) if (avg_precision + avg_recall) > 0 else 0
    return avg_precision, avg_recall, avg_f1

# -------------------- 5. Load and Prepare Data --------------------
model1_data = pd.read_csv("Model1_9more_Br_v1_CN2636.csv")
texts_h1 = model1_data['texts'].tolist()
labels_h1 = model1_data.iloc[:, 1].values.tolist()

model2_data = pd.read_csv("Model2_9more_Br_v1_CN2636.csv")
texts_h2 = model2_data['texts'].tolist()
labels_h2 = model2_data.iloc[:, 1].values.tolist()

model3_data = pd.read_csv("Model3_9more_Br_v1_CN2636.csv")
texts_h3 = model3_data['texts'].tolist()
labels_h3 = model3_data.iloc[:, 1:23].values.tolist()

def split_data(texts, labels, train_ratio=0.7, val_ratio=0.1, test_ratio=0.2):
    total_samples = len(texts)
    train_size = int(total_samples * train_ratio)
    val_size = int(total_samples * val_ratio)
    test_texts = texts[train_size + val_size:]
    test_labels = labels[train_size + val_size:]
    return test_texts, test_labels

test_texts_h1, test_labels_h1 = split_data(texts_h1, labels_h1)
test_texts_h2, test_labels_h2 = split_data(texts_h2, labels_h2)
test_texts_h3, test_labels_h3 = split_data(texts_h3, labels_h3)

# -------------------- 6. Load Model --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
num_labels_h3 = 22

model = HierarchicalClassifier(num_labels_h3=num_labels_h3)
model.load_state_dict(torch.load("model_9_more_aga_BREAST_CANCER_V1_Clinical-Longformer.pth", map_location=device))
model.to(device)
model.eval()

# -------------------- 7. Tokenizer and DataLoader --------------------
tokenizer = AutoTokenizer.from_pretrained("yikuan8/Clinical-Longformer")
test_dataset = TextDataset(test_texts_h3, test_labels_h1, test_labels_h2, test_labels_h3, tokenizer)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

# -------------------- 8. Evaluate --------------------
criterion = nn.BCEWithLogitsLoss()
test_loss_h1, test_loss_h2, test_loss_h3, preds_h1, preds_h2, preds_h3, lbls_h1_out, lbls_h2_out, lbls_h3_out = evaluate(model, test_loader, criterion, device)

# H1 Metrics
preds_h1_bin = (np.array(preds_h1) > 0.5).astype(int)
acc_h1 = accuracy_score(lbls_h1_out, preds_h1_bin)
prec_h1 = precision_score(lbls_h1_out, preds_h1_bin, average='micro')
rec_h1 = recall_score(lbls_h1_out, preds_h1_bin, average='micro')
f1_h1 = f1_score(lbls_h1_out, preds_h1_bin, average='micro')
print(f"[H1] Loss: {test_loss_h1:.4f} | Acc: {acc_h1:.4f} | Prec: {prec_h1:.4f} | Rec: {rec_h1:.4f} | F1: {f1_h1:.4f}")

# H2 Metrics
preds_h2_bin = (np.array(preds_h2) > 0.5).astype(int)
acc_h2 = accuracy_score(lbls_h2_out, preds_h2_bin)
prec_h2 = precision_score(lbls_h2_out, preds_h2_bin, average='micro')
rec_h2 = recall_score(lbls_h2_out, preds_h2_bin, average='micro')
f1_h2 = f1_score(lbls_h2_out, preds_h2_bin, average='micro')
print(f"[H2] Loss: {test_loss_h2:.4f} | Acc: {acc_h2:.4f} | Prec: {prec_h2:.4f} | Rec: {rec_h2:.4f} | F1: {f1_h2:.4f}")

# H3 Metrics
preds_h3_bin = (np.array(preds_h3) > 0.5).astype(int)
lbls_h3_array = np.array(lbls_h3_out)
acc_h3 = custom_accuracy(lbls_h3_array, preds_h3_bin)
prec_h3, rec_h3, f1_h3 = custom_precision_recall_f1(lbls_h3_array, preds_h3_bin)
print(f"[H3] Loss: {test_loss_h3:.4f} | Custom Acc: {acc_h3:.4f} | Prec: {prec_h3:.4f} | Rec: {rec_h3:.4f} | F1: {f1_h3:.4f}")

