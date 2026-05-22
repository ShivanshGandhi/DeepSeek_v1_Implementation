import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from config import DeepSeekConfig
from model import DeepSeek
from tqdm import tqdm
import math
from dataset_creation import DeepSeekDataset

def get_scheduler(optimizer, warmup_steps, max_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (max_steps - warmup_steps)
        return 0.1 + 0.5 * (1 - 0.1) * (1 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train(model, train_loader, val_loader, config, device):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        betas=(0.9, 0.95),
        weight_decay=config.weight_decay
    )
    scheduler = get_scheduler(optimizer, config.warmup_steps, config.max_steps)
    train_iter = iter(train_loader)

    model.train()
    optimizer.zero_grad()

    pbar = tqdm(range(config.max_steps), desc="Training")

    for step in pbar:
        # --- gradient accumulation ---
        for micro_step in tqdm(range(config.grad_accum_steps), desc="Micro-batch", leave=False):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, config.vocab_size), y.view(-1))
            loss = loss / config.grad_accum_steps
            loss.backward()

        # --- update ---
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        # --- update tqdm bar ---
        train_loss = loss.item() * config.grad_accum_steps
        pbar.set_postfix({
            "loss" : f"{train_loss:.4f}",
            "lr"   : f"{scheduler.get_last_lr()[0]:.6f}"
        })

        # --- validation ---
        if step % config.val_every == 0:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                val_pbar = tqdm(val_loader, desc=f"Validation step {step}", leave=False)
                for x, y in val_pbar:
                    x, y = x.to(device), y.to(device)
                    logits = model(x)
                    val_loss += F.cross_entropy(logits.view(-1, config.vocab_size), y.view(-1)).item()
            avg_val_loss = val_loss / len(val_loader)
            tqdm.write(f"Step {step} | Val Loss: {avg_val_loss:.4f}")
            model.train()

        # --- checkpoint ---
        if step % config.save_every == 0:
            torch.save({
                "step"      : step,
                "model"     : model.state_dict(),
                "optimizer" : optimizer.state_dict(),
                "scheduler" : scheduler.state_dict(),
            }, f"checkpoint_{step}.pt")
            tqdm.write(f"Step {step} | Checkpoint saved")


if __name__ == "__main__":
    config = DeepSeekConfig()
    model = DeepSeek(config)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")    
    model.to(device)
    model = torch.compile(model)
    train_dataset = DeepSeekDataset("train.bin", config.max_seq_len)
    val_dataset = DeepSeekDataset("val.bin", config.max_seq_len)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    train(model, train_loader, val_loader, config, device)