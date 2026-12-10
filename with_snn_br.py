



import os
import random
import gc
import subprocess
import sys

from pathlib import Path
from tqdm import tqdm

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from transformers import AutoTokenizer, AutoModel
from sklearn.linear_model import LogisticRegression
from sklearn.utils import resample

try:
    import statsmodels.api as sm
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "--user", "install", "statsmodels"])
    import statsmodels.api as sm

CSV_IN             = "annotated_breast_cancer_with_relapse_head_renamed.csv"
EMBEDDINGS_OUT     = "bc22_with_embeddings_final_n2.csv"
CLEAN_CSV_OUT      = "bc22_cleaned_final_n2.csv"
RESULTS_OUT        = "CATE_Br_Cancer_final_n2.csv"

GPU_ID             = "0"
BATCH_SIZE_EMB     = 128
EMB_MAX_LENGTH     = 512
N_EPOCHS           = 50
SIAMESE_BATCH_SIZE = 256
LR                 = 1e-4

SEED               = 42
BOOTSTRAPS         = 100

TOTAL_SAMPLES      = 7108
MIN_N              = 500
HALF_N             = TOTAL_SAMPLES // 2

SDMH_COLS = [
    "sd","hch","omc","fu","ri","ns","v","jo","smi","mds","ap","md","sm",
    "cfd","aad","ci","fel","pdis","is","ate","ih","fhrb"
]

os.environ["CUDA_VISIBLE_DEVICES"] = GPU_ID
os.environ["TOKENIZERS_PARALLELISM"] = "false"
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not Path(EMBEDDINGS_OUT).is_file():
    print(" Generating Clinical-Longformer embeddings …")
    tokenizer = AutoTokenizer.from_pretrained("yikuan8/Clinical-Longformer")
    model_embed = AutoModel.from_pretrained("yikuan8/Clinical-Longformer").to(device).eval()

    chunks = []
    for chunk in pd.read_csv(CSV_IN, chunksize=1000):
        chunk.columns = chunk.columns.str.strip().str.lower()
        chunk = chunk.dropna(subset=["texts"]).reset_index(drop=True)

        texts = chunk["texts"].tolist()
        embeddings = []
        for i in tqdm(range(0, len(texts), BATCH_SIZE_EMB), desc="Embedding", leave=False):
            batch = tokenizer(
                texts[i : i + BATCH_SIZE_EMB],
                padding="max_length",
                truncation=True,
                max_length=EMB_MAX_LENGTH,
                return_tensors="pt"
            ).to(device)
            with torch.no_grad():
                out = model_embed(**batch).last_hidden_state.mean(dim=1)
                embeddings.extend(out.cpu().float().numpy())
            del batch, out
            torch.cuda.empty_cache()

        chunk["embeddings"] = embeddings
        chunks.append(chunk)
        del texts, embeddings, chunk
        gc.collect()

    pd.concat(chunks, ignore_index=True).to_csv(EMBEDDINGS_OUT, index=False)
    print(f" Saved embeddings to {EMBEDDINGS_OUT}")
else:
    print(" Embeddings file found; skipping generation.")

print(" Cleaning and parsing embeddings …")
df = pd.read_csv(EMBEDDINGS_OUT)
df.columns = df.columns.str.strip().str.lower()

def parse_emb(s: str) -> np.ndarray:
    s = s.strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1]
    s = s.replace("\n", " ")
    vec = np.fromstring(s, sep=" ", dtype=np.float32)
    if vec.size != 768:
        vec = np.fromstring(s, sep=",", dtype=np.float32)
    if vec.size != 768:
        raise ValueError(f"Expected 768 dims but got {vec.size}")
    return vec

df["embeddings"] = df["embeddings"].apply(parse_emb)
emb_mat = np.stack(df["embeddings"].values).astype(np.float32)
emb_df  = pd.DataFrame(emb_mat, columns=[f"emb_{i}" for i in range(768)])
df = pd.concat([df.drop(columns=["embeddings"]), emb_df], axis=1)
del emb_mat, emb_df
gc.collect()

df["relapse"] = pd.to_numeric(df["relapse"], errors="coerce").fillna(0).astype(int)
for c in SDMH_COLS:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

df.to_csv(CLEAN_CSV_OUT, index=False)
print(f" Cleaned data saved to {CLEAN_CSV_OUT}")

class SiameseNetwork(nn.Module):
    def __init__(self, dim_in: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim_in, 512, bias=False),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256, bias=False),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128, bias=False)
        )
    def forward_once(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=1)

class SiameseDataset(Dataset):
    def __init__(self, X: np.ndarray, t: np.ndarray):
        self.X = X.astype(np.float32)
        self.t = t.astype(np.int8)
    def __len__(self): return len(self.X)
    def __getitem__(self, idx):
        anc = self.X[idx]; a_t = self.t[idx]
        pos_idx = random.choice(np.where(self.t == a_t)[0])
        while pos_idx == idx:
            pos_idx = random.choice(np.where(self.t == a_t)[0])
        pos = self.X[pos_idx]
        neg_pool = self.X[self.t != a_t]
        neg = neg_pool[np.argmax(np.linalg.norm(neg_pool - anc, axis=1))]
        return torch.from_numpy(anc), torch.from_numpy(pos), torch.from_numpy(neg)

def estimate_cate(X: np.ndarray, t: np.ndarray, y: np.ndarray, boot: int = 100):
    base = pd.DataFrame(X)
    base["t"] = t; base["y"] = y
    ps_model = LogisticRegression(max_iter=1000).fit(base.drop(columns=["t","y"]), base["t"])
    base["ps"] = ps_model.predict_proba(base.drop(columns=["t","y"]))[:,1].clip(1e-3,1e-3)
    eff = []
    for _ in range(boot):
        s = resample(base, replace=True, random_state=random.randint(0, int(1e6)))
        w = (s["t"]/s["ps"]) + ((1 - s["t"])/(1 - s["ps"]))
        ate = (
            (s["y"] * w * s["t"]).sum() / (w * s["t"]).sum()
            - (s["y"] * w * (1 - s["t"])).sum() / (w * (1 - s["t"])).sum()
        )
        eff.append(ate)
    return float(np.mean(eff)), *np.percentile(eff, [2.5, 97.5])

print("\n Starting controlled CATE estimation…\n")
results = []

X_all = df[[c for c in df.columns if c.startswith("emb_")]].values
y_all = df["relapse"].values

for det in SDMH_COLS:
    if det not in df.columns or df[det].nunique() < 2:
        print(f"{det.upper():<5} skipped (no variation)")
        continue

    print(f"→ Processing {det.upper()}")

    t_all = df[det].values
    temp  = pd.DataFrame(X_all)
    temp["t"], temp["y"] = t_all, y_all

    treated_pool   = temp[temp["t"]==1]
    untreated_pool = temp[temp["t"]==0]

    choices = list(range(MIN_N, TOTAL_SAMPLES - MIN_N + 1))
    if HALF_N in choices: choices.remove(HALF_N)
    treated_n = random.choice(choices)
    untreated_n = TOTAL_SAMPLES - treated_n

    treated_sample = treated_pool.sample(
        n=treated_n,
        replace=(len(treated_pool)<treated_n),
        random_state=SEED
    )
    untreated_sample = untreated_pool.sample(
        n=untreated_n,
        replace=(len(untreated_pool)<untreated_n),
        random_state=SEED
    )
    df_final = pd.concat([treated_sample, untreated_sample]) \
                  .sample(frac=1, random_state=SEED) \
                  .reset_index(drop=True)

    X_final = df_final.drop(columns=["t","y"]).values.astype(np.float32)
    t_final = df_final["t"].values.astype(int)
    y_final = df_final["y"].values.astype(int)

    ds     = SiameseDataset(X_final, t_final)
    loader = DataLoader(ds, batch_size=SIAMESE_BATCH_SIZE, shuffle=True, num_workers=2)
    model  = SiameseNetwork(X_final.shape[1]).to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=LR)
    lossfn = nn.CosineEmbeddingLoss(margin=0.3)

    model.train()
    for ep in range(N_EPOCHS):
        total_loss = 0.0
        for anc, pos, neg in loader:
            anc, pos, neg = anc.to(device), pos.to(device), neg.to(device)
            ae = model.forward_once(anc)
            pe = model.forward_once(pos)
            ne = model.forward_once(neg)
            loss = lossfn(ae, pe, torch.ones(len(anc),device=device)) + \
                   lossfn(ae, ne, -torch.ones(len(anc),device=device))
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()
        if (ep+1)%10==0 or ep==0:
            print(f"   Epoch {ep+1:02d}/{N_EPOCHS} loss={total_loss/len(loader):.4f}")
    del loader, opt; torch.cuda.empty_cache(); gc.collect()

    model.eval()
    with torch.no_grad():
        X_tensor   = torch.from_numpy(X_final).to(device)
        X_embedded = model.forward_once(X_tensor).cpu().numpy()
    del model; torch.cuda.empty_cache(); gc.collect()

    ate, ci_l, ci_u = estimate_cate(X_embedded, t_final, y_final, boot=BOOTSTRAPS)
    ols = sm.OLS(y_final, sm.add_constant(pd.DataFrame({"t":t_final}))).fit()
    pval = float(ols.pvalues["t"])

    results.append({
        "Determinant":    det.upper(),
        "Treated":        treated_n,
        "Untreated":      untreated_n,
        "CATE":           ate,
        "p-value":        pval,
        "95% CI Lower":   ci_l,
        "95% CI Upper":   ci_u
    })

    print(f" Treated={treated_n}, Untreated={untreated_n} | "
          f"CATE={ate:.4f} | p={pval:.4f} | CI=[{ci_l:.4f},{ci_u:.4f}]\n")

pd.DataFrame(results).to_csv(RESULTS_OUT, index=False)
print(f" Finished! Results saved to {RESULTS_OUT}")