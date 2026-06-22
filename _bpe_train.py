import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer

torch.set_num_threads(2)


class NextTokenDataset(Dataset):
    def __init__(self, data, block_size):
        self.data = data
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + self.block_size + 1]
        return x, y


class Head(nn.Module):
    def __init__(self, emb_dim, head_size, block_size, dropout=0.1):
        super().__init__()
        self.key = nn.Linear(emb_dim, head_size, bias=False)
        self.query = nn.Linear(emb_dim, head_size, bias=False)
        self.value = nn.Linear(emb_dim, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        wei = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        return wei @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_dim, num_heads, block_size, dropout=0.1):
        super().__init__()
        head_size = emb_dim // num_heads
        self.heads = nn.ModuleList([Head(emb_dim, head_size, block_size, dropout) for _ in range(num_heads)])
        self.proj = nn.Linear(emb_dim, emb_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        out = self.dropout(out)
        return out


class FeedForward(nn.Module):
    def __init__(self, emb_dim, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            nn.ReLU(),
            nn.Linear(4 * emb_dim, emb_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, emb_dim, num_heads, block_size, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(emb_dim)
        self.sa = MultiHeadAttention(emb_dim, num_heads, block_size, dropout)
        self.ln2 = nn.LayerNorm(emb_dim)
        self.ffwd = FeedForward(emb_dim, dropout)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, block_size, emb_dim=64, num_heads=4, num_layers=3, dropout=0.1):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, emb_dim)
        self.position_embedding = nn.Embedding(block_size, emb_dim)
        self.blocks = nn.Sequential(*[Block(emb_dim, num_heads, block_size, dropout) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(emb_dim)
        self.lm_head = nn.Linear(emb_dim, vocab_size)

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        h = self.token_embedding(x) + self.position_embedding(pos)[None]
        h = self.blocks(h)
        h = self.ln_f(h)
        return self.lm_head(h)


def sequence_cross_entropy(logits, targets):
    return F.cross_entropy(logits.transpose(1, 2), targets)


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, total_count = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = sequence_cross_entropy(logits, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * xb.size(0)
        total_count += xb.size(0)
    return total_loss / total_count


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total_loss, total_count = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = sequence_cross_entropy(logits, yb)
        total_loss += loss.item() * xb.size(0)
        total_count += xb.size(0)
    return total_loss / total_count


import os

CHECKPOINT = "tinygpt_sherlock_bpe.pt"
TARGET_EPOCHS = int(os.environ.get("TARGET_EPOCHS", 15))  # absolute epoch count to reach (not "more epochs")
PATIENCE = 4
MIN_DELTA = 0.001

tokenizer = Tokenizer.from_file("bpe_tokenizer.json")
vocab_size = tokenizer.get_vocab_size()
text = open("DataSet.txt", "r", encoding="utf-8").read()
data = torch.tensor(tokenizer.encode(text).ids, dtype=torch.long)
print("vocab_size:", vocab_size, "total tokens:", len(data))

block_size = 64
batch_size = 128
val_frac = 0.1
n = int(len(data) * (1 - val_frac))
train_data, val_data = data[:n], data[n:]

train_loader = DataLoader(NextTokenDataset(train_data, block_size), batch_size=batch_size, shuffle=True)
val_loader = DataLoader(NextTokenDataset(val_data, block_size), batch_size=batch_size, shuffle=False)
print("train steps/epoch:", len(train_loader), "val steps/epoch:", len(val_loader))

device = "cpu"
model = TinyGPT(vocab_size, block_size, emb_dim=64, num_heads=4, num_layers=3).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
print("num params:", sum(p.numel() for p in model.parameters()))

history = []
best_val_loss = float("inf")
patience_count = 0
start_epoch = 0

if os.path.exists(CHECKPOINT):
    ckpt = torch.load(CHECKPOINT, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    history = list(ckpt["history"])
    start_epoch = history[-1][0] + 1
    best_val_loss = min(h[2] for h in history)
    print(f"resuming from epoch {start_epoch} | best_val_loss so far: {best_val_loss:.4f}", flush=True)

if start_epoch >= TARGET_EPOCHS:
    print(f"target already reached (epoch {start_epoch - 1} >= target {TARGET_EPOCHS - 1}), nothing to do", flush=True)
    raise SystemExit(0)

t_start = time.time()
for epoch in range(start_epoch, TARGET_EPOCHS):
    t0 = time.time()
    train_loss = train_one_epoch(model, train_loader, optimizer, device)
    val_loss = evaluate(model, val_loader, device)
    dt = time.time() - t0
    history.append((epoch, train_loss, val_loss, dt))
    print(f"epoch {epoch:2d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | {dt:.1f}s", flush=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab_size": vocab_size,
            "block_size": block_size,
            "history": history,
        },
        CHECKPOINT,
    )

    if val_loss < best_val_loss - MIN_DELTA:
        best_val_loss = val_loss
        patience_count = 0
    else:
        patience_count += 1
        print(f"  no improvement ({patience_count}/{PATIENCE})", flush=True)
        if patience_count >= PATIENCE:
            print(f"early stopping at epoch {epoch} | best val loss {best_val_loss:.4f}", flush=True)
            break

print(f"total training time: {(time.time() - t_start):.1f}s")
print("saved checkpoint to", CHECKPOINT)
