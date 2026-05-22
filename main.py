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
import tiktoken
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
        if step % config.save_every == 0 and step > 0:
            torch.save({
                "step"      : step,
                "model"     : model.state_dict(),
                "optimizer" : optimizer.state_dict(),
                "scheduler" : scheduler.state_dict(),
                "config"    : config,
            }, f"checkpoints/checkpoint_{step}.pt")
            tqdm.write(f"Step {step} | Checkpoint saved → checkpoints/checkpoint_{step}.pt")

    # --- save final model ---
    torch.save({
        "step"      : config.max_steps,
        "model"     : model.state_dict(),
        "optimizer" : optimizer.state_dict(),
        "scheduler" : scheduler.state_dict(),
        "config"    : config,
    }, "checkpoints/checkpoint_final.pt")
    tqdm.write("Training complete | Final checkpoint saved → checkpoints/checkpoint_final.pt")


def load_checkpoint(path, device):
    checkpoint = torch.load(path, map_location=device)
    config     = checkpoint["config"]
    model      = DeepSeek(config).to(device)
    model.load_state_dict(checkpoint["model"])
    print(f"Loaded checkpoint from step {checkpoint['step']}")
    return model, config


def generate(model, prompt, enc, device, max_new_tokens=200, temperature=0.8, top_k=50):
    model.eval()
    tokens = enc.encode(prompt)
    x = torch.tensor(tokens).unsqueeze(0).to(device)  # (1, seq_len)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            # crop to max_seq_len if needed
            x_cond = x if x.shape[1] <= model.config.max_seq_len else x[:, -model.config.max_seq_len:]
            logits = model(x_cond)                     # (1, seq_len, vocab_size)
            logits = logits[0, -1, :] / temperature    # (vocab_size,) — last token only

            # top-k sampling
            if top_k is not None:
                values, _ = torch.topk(logits, top_k)
                logits[logits < values[-1]] = float("-inf")

            probs     = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).unsqueeze(0)  # (1, 1)
            x = torch.cat([x, next_token], dim=1)

    return enc.decode(x[0].tolist())


def test(checkpoint_path, prompts, device, max_new_tokens=200, temperature=0.8, top_k=50):
    enc   = tiktoken.get_encoding("cl100k_base")
    model, config = load_checkpoint(checkpoint_path, device)
    model.eval()

    print("\n" + "="*60)
    print("GENERATION TEST")
    print("="*60)

    for i, prompt in enumerate(prompts):
        print(f"\n--- Prompt {i+1} ---")
        print(f"Input : {prompt}")
        output = generate(model, prompt, enc, device, max_new_tokens, temperature, top_k)
        print(f"Output: {output}")
        print("-"*60)


if __name__ == "__main__":
    import os
    os.makedirs("checkpoints", exist_ok=True)

    config = DeepSeekConfig()
    device = torch.device(
        "cuda" if torch.cuda.is_available() else
        "mps"  if torch.backends.mps.is_available() else
        "cpu"
    )
    print(f"Using device: {device}")

    # --- train ---
    model = DeepSeek(config).to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    model = torch.compile(model)

    train_dataset = DeepSeekDataset("train.bin", config.max_seq_len)
    val_dataset   = DeepSeekDataset("val.bin",   config.max_seq_len)
    train_loader  = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True,  num_workers=0)
    val_loader    = DataLoader(val_dataset,   batch_size=config.batch_size, shuffle=False, num_workers=0)

    train(model, train_loader, val_loader, config, device)

    # --- test after training ---
    test_prompts = [
        "Once upon a time",
        "The theory of relativity states that",
        "In machine learning, a transformer is",
    ]
    test("checkpoints/checkpoint_final.pt", test_prompts, device)