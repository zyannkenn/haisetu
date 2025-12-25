import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
from huggingface_hub import hf_hub_download


# --- モデル定義（meta.json と pt の中身から復元できる形） ---
class GRUTimeToNext(nn.Module):
    def __init__(self, n_residents: int, feature_dim: int, emb_dim: int, hidden_dim: int):
        super().__init__()
        self.emb = nn.Embedding(n_residents, emb_dim)
        self.gru = nn.GRU(input_size=feature_dim, hidden_size=hidden_dim, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, resident_id):
        # x: (B, T, F)   resident_id: (B,)
        _, h = self.gru(x)              # h: (1, B, H)
        h = h.squeeze(0)                # (B, H)
        e = self.emb(resident_id)       # (B, E)
        z = torch.cat([h, e], dim=-1)   # (B, H+E)
        y = self.head(z)                # (B, 1)
        return y.squeeze(-1)            # (B,)


def load_from_hf(repo_id: str):
    # Dataset repo なので repo_type="dataset" が重要
    meta_path = hf_hub_download(repo_id=repo_id, filename="meta.json", repo_type="dataset")
    urine_path = hf_hub_download(repo_id=repo_id, filename="urine_gru.pt", repo_type="dataset")
    stool_path = hf_hub_download(repo_id=repo_id, filename="stool_gru.pt", repo_type="dataset")

    with open(meta_path, "r") as f:
        meta = json.load(f)

    feature_cols = meta["feature_cols"]
    seq_len = int(meta["seq_len"])
    n_residents = int(meta.get("n_residents", 1))
    emb_dim = int(meta["model"]["emb_dim"])
    hidden_dim = int(meta["model"]["hidden_dim"])

    urine_sd = torch.load(urine_path, map_location="cpu")  # state_dict
    stool_sd = torch.load(stool_path, map_location="cpu")

    feature_dim = len(feature_cols)

    urine_model = GRUTimeToNext(n_residents, feature_dim, emb_dim, hidden_dim)
    stool_model = GRUTimeToNext(n_residents, feature_dim, emb_dim, hidden_dim)

    urine_model.load_state_dict(urine_sd)
    stool_model.load_state_dict(stool_sd)

    urine_model.eval()
    stool_model.eval()

    return meta, urine_model, stool_model


def load_last_seq(features_csv: str, resident_id: int, feature_cols, seq_len: int):
    df = pd.read_csv(features_csv)
    # build_features.py 側で "t" を作ってる想定
    if "t" in df.columns:
        df["t"] = pd.to_datetime(df["t"])
        df = df.sort_values(["resident_id", "t"])

    g = df[df["resident_id"] == resident_id].copy()
    if len(g) < seq_len:
        raise ValueError(f"resident_id={resident_id} has only {len(g)} rows (< seq_len={seq_len}).")

    g = g.tail(seq_len)
    x = g[feature_cols].to_numpy(dtype=np.float32)  # (T,F)
    x = torch.from_numpy(x).unsqueeze(0)            # (1,T,F)
    rid = torch.tensor([resident_id], dtype=torch.long)  # (1,)
    return x, rid, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo_id", default="misakidesu/unti")
    ap.add_argument("--features_csv", required=True)
    ap.add_argument("--resident_id", type=int, required=True)
    args = ap.parse_args()

    meta, urine_model, stool_model = load_from_hf(args.repo_id)

    x, rid, g = load_last_seq(
        features_csv=args.features_csv,
        resident_id=args.resident_id,
        feature_cols=meta["feature_cols"],
        seq_len=int(meta["seq_len"]),
    )

    with torch.no_grad():
        urine_h = float(urine_model(x, rid).item())
        stool_h = float(stool_model(x, rid).item())

    # 最終時刻も一緒に出す（便利）
    last_t = g["t"].iloc[-1] if "t" in g.columns else None
    print({"t": str(last_t), "resident_id": args.resident_id, "urine_h": urine_h, "stool_h": stool_h})


if __name__ == "__main__":
    main()