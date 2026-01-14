import os
import argparse
from typing import Tuple
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config import PipelineConfig
from data import EGMDDataset
from model import DrumConformer
from metrics import compute_pos_weight, frame_metrics
from utils import set_seed, get_device


def collate_pad(batch):
    # batch: List[(mel, target, length)] with variable T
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


def run_train(cfg: PipelineConfig, args: argparse.Namespace):
    set_seed(42)
    device = get_device()

    # base_ds = EGMDDataset(
    #     root=cfg.paths.dataset_root,
    #     meta=cfg.paths.meta,
    #     split="all",
    #     config=cfg,
    #     window_seconds=None,
    # )
    # N = len(base_ds)
    # idx = torch.randperm(N)
    # n_train = int(0.8 * N)
    # n_val = int(0.1 * N)
    # train_idx = idx[:n_train]
    # val_idx = idx[n_train:n_train + n_val]
    # # Use the same base_ds to ensure indices align
    # train_ds = torch.utils.data.Subset(base_ds, train_idx.tolist())
    # val_ds = torch.utils.data.Subset(base_ds, val_idx.tolist())


    train_ds = EGMDDataset(
        root=cfg.paths.dataset_root,
        meta=cfg.paths.meta,
        split="train",
        config=cfg,
        window_seconds=cfg.train.window_seconds,
    )
    val_ds = EGMDDataset(
        root=cfg.paths.dataset_root,
        meta=cfg.paths.meta,
        split="validation",
        config=cfg,
        window_seconds=cfg.train.window_seconds,
    )
    print(f"train_ds: {len(train_ds)}")
    print(f"val_ds: {len(val_ds)}")


    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        collate_fn=collate_pad,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.train.num_workers,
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

    print(f"Num trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    # Compute pos_weight from a subset of train data for speed
    sample_labels = []
    # get from train_loader
    
    import numpy as np
    random_idx = np.random.choice(len(train_ds), min(len(train_ds), 1000), replace=False)
    for i in random_idx:
        _, t, _ = train_ds[i]
        sample_labels.append(t)
    label_stack = torch.cat(sample_labels, dim=0)
    print(f"label_stack sum across axis 0: {label_stack.sum(axis=0)}")
    # import pdb; pdb.set_trace()
    pos_weight = compute_pos_weight(label_stack)
    print(f"pos_weight before clamping: {pos_weight}")
    pos_weight = pos_weight.clamp(max=100)
    print(f"pos_weight after clamping: {pos_weight}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device), reduction="none")
    optimizer = optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6)

    scaler = torch.amp.GradScaler('cuda', enabled=cfg.train.mixed_precision)

    best_val_f1 = 0.0
    epochs_no_improve = 0
    os.makedirs(cfg.paths.checkpoints_dir, exist_ok=True)
    log_dir = os.path.join(cfg.paths.checkpoints_dir, "runs")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)

    ckpt_path = os.path.join(cfg.paths.checkpoints_dir, "last.pt")
    start_epoch = 0
    
    if os.path.exists(ckpt_path) and args.reload:
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state.get("scaler", {}))
        start_epoch = state.get("epoch", 0) + 1
        best_val_f1 = state.get("best_val_f1", 0.0)
        print(f"Resumed from {ckpt_path} at epoch {start_epoch}")

    for epoch in range(start_epoch, cfg.train.epochs):
        model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"train epoch {epoch}", dynamic_ncols=True)
        for batch_idx, (mel, tgt, lengths) in enumerate(pbar):
            mel = mel.to(device)
            tgt = tgt.to(device)
            lengths = lengths.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda', enabled=cfg.train.mixed_precision):
                logits = model(mel, lengths)
                loss_all = criterion(logits, tgt)
                # mask padded timesteps
                mask = torch.arange(logits.shape[1], device=device)[None, :] < lengths[:, None]
                loss = (loss_all * mask.unsqueeze(-1)).sum() / (mask.sum() * logits.shape[-1]).clamp(min=1)
            writer.add_scalar("train/loss", float(loss.item()), epoch * len(train_loader) + batch_idx)
            pbar.set_postfix_str(f"loss={loss.item():.4f}")
            scaler.scale(loss).backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            writer.add_scalar("train/grad_norm", float(gnorm), epoch * len(train_loader) + batch_idx)
            writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch * len(train_loader) + batch_idx)
            total_loss += loss.item()
        

        # Validation
        model.eval()
        with torch.no_grad():
            val_loss_total = 0.0
            precision_accum = 0.0
            recall_accum = 0.0
            f1_accum = 0.0
            count = 0
            for mel, tgt, lengths in tqdm(val_loader, desc=f"val epoch {epoch}", dynamic_ncols=True):
                mel = mel.to(device)
                tgt = tgt.to(device)
                lengths = lengths.to(device)
                logits = model(mel, lengths)
                probs = torch.sigmoid(logits)
                loss_all_v = criterion(logits, tgt)
                mask_v = torch.arange(logits.shape[1], device=device)[None, :] < lengths[:, None]
                loss_v = (loss_all_v * mask_v.unsqueeze(-1)).sum() / (mask_v.sum() * logits.shape[-1]).clamp(min=1)
                val_loss_total += loss_v.item()
                m = frame_metrics(tgt, probs, threshold=0.5)
                precision_accum += m["precision"]
                recall_accum += m["recall"]
                f1_accum += m["f1"]
                count += 1
            val_loss_avg = val_loss_total / max(1, count)
            val_precision = precision_accum / max(1, count)
            val_recall = recall_accum / max(1, count)
            val_f1 = f1_accum / max(1, count)
        writer.add_scalar("train/loss_epoch_avg", total_loss / len(train_loader), epoch)
        writer.add_scalar("val/loss", val_loss_avg, epoch)
        writer.add_scalar("val/precision", val_precision, epoch)
        writer.add_scalar("val/recall", val_recall, epoch)
        writer.add_scalar("val/f1", val_f1, epoch)
        writer.flush()

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(cfg.paths.checkpoints_dir, "best.pt"))
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= 5:
                print("early stopping")
                break
        scheduler.step(val_f1)

        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_val_f1": best_val_f1,
        }, ckpt_path)

        current_lr = optimizer.param_groups[0]["lr"]
        writer.add_scalar("lr/epoch", current_lr, epoch)
        print(f"epoch={epoch} lr={current_lr:.6f} train_loss={total_loss/len(train_loader):.4f} val_loss={val_loss_avg:.4f} val_precision={val_precision:.4f} val_recall={val_recall:.4f} val_f1={val_f1:.4f}")

    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()

    cfg = PipelineConfig()
    run_train(cfg, args)