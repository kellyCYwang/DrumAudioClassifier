import os
import sys
from typing import Dict
import csv

import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import PipelineConfig
from data import EGMDDataset
from model import DrumConformer
from metrics import frame_metrics


def collate_pad(batch):
    n_mels = batch[0][0].shape[0]
    C = batch[0][1].shape[-1]
    max_T = max(x[2] for x in batch)
    B = len(batch)
    mel = torch.zeros(B, n_mels, max_T)
    tgt = torch.zeros(B, max_T, C)
    lengths = torch.tensor([x[2] for x in batch], dtype=torch.long)
    for i, (m, t, L) in enumerate(batch):
        mel[i, :, :L] = m
        tgt[i, :L] = t
    return mel, tgt, lengths


def main():
    cfg = PipelineConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = EGMDDataset(
        root=cfg.paths.dataset_root,
        meta=cfg.paths.meta,
        split="test",
        config=cfg,
        window_seconds=cfg.train.window_seconds,
    )

    loader = DataLoader(
        ds,
        batch_size=cfg.eval.batch_size,
        shuffle=False,
        num_workers=cfg.eval.num_workers,
        collate_fn=collate_pad,
        pin_memory=True,
    )

    model = DrumConformer(
        num_classes=len(cfg.classes.classes),
        input_mels=cfg.features.n_mels,
        d_model=cfg.model.d_model,
        n_heads=cfg.model.n_heads,
        num_layers=cfg.model.num_layers,
        depthwise_conv_kernel_size=cfg.model.depthwise_conv_kernel_size,
        dropout=cfg.model.dropout,
    ).to(device)

    ckpt_path = os.path.join(cfg.paths.checkpoints_dir, "best.pt")
    state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    precision_accum = 0.0
    recall_accum = 0.0
    f1_accum = 0.0
    count = 0
    class_names = cfg.classes.classes
    C = len(class_names)
    tp = torch.zeros(C)
    fp = torch.zeros(C)
    fn = torch.zeros(C)

    with torch.no_grad():
        for mel, tgt, lengths in loader:
            mel = mel.to(device)
            tgt = tgt.to(device)
            lengths = lengths.to(device)
            logits = model(mel, lengths)
            probs = torch.sigmoid(logits)
            m = frame_metrics(tgt, probs, threshold=0.5)
            precision_accum += m["precision"]
            recall_accum += m["recall"]
            f1_accum += m["f1"]
            count += 1
            pred = (probs >= 0.5).float()
            mask = (torch.arange(probs.shape[1], device=device)[None, :] < lengths[:, None]).unsqueeze(-1)
            tp += ((tgt * pred) * mask).sum(dim=(0, 1)).cpu()
            fp += (((1 - tgt) * pred) * mask).sum(dim=(0, 1)).cpu()
            fn += ((tgt * (1 - pred)) * mask).sum(dim=(0, 1)).cpu()

    val_precision = precision_accum / max(1, count)
    val_recall = recall_accum / max(1, count)
    val_f1 = f1_accum / max(1, count)
    print(f"precision={val_precision:.4f} recall={val_recall:.4f} f1={val_f1:.4f}")

    precision_c = tp / (tp + fp + 1e-8)
    recall_c = tp / (tp + fn + 1e-8)
    f1_c = 2 * precision_c * recall_c / (precision_c + recall_c + 1e-8)
    out_csv = os.path.join(cfg.paths.checkpoints_dir, "test_per_class.csv")
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "f1", "tp", "fp", "fn", "support"])
        for i, cname in enumerate(class_names):
            support = (tp[i] + fn[i]).item()
            w.writerow([cname, float(precision_c[i].item()), float(recall_c[i].item()), float(f1_c[i].item()), float(tp[i].item()), float(fp[i].item()), float(fn[i].item()), support])
    for i, cname in enumerate(class_names):
        print(f"{cname}: precision={precision_c[i].item():.4f} recall={recall_c[i].item():.4f} f1={f1_c[i].item():.4f}")


if __name__ == "__main__":
    main()