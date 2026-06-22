import argparse
import re

import torch
import torch.nn as nn
import torch.nn.functional as F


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
    def __init__(self, vocab_size, block_size, emb_dim, num_heads, num_layers, dropout=0.1):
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


def infer_architecture(state_dict):
    emb_dim = state_dict["token_embedding.weight"].shape[1]
    num_layers = len({k.split(".")[1] for k in state_dict if k.startswith("blocks.")})
    head_size = state_dict["blocks.0.sa.heads.0.key.weight"].shape[0]
    num_heads = emb_dim // head_size
    return emb_dim, num_heads, num_layers


@torch.no_grad()
def generate_char(model, block_size, stoi, itos, start_text, max_new_tokens, temperature):
    device = next(model.parameters()).device
    context = torch.zeros((1, block_size), dtype=torch.long, device=device)
    for ch in start_text:
        if ch in stoi:
            ix = torch.tensor([[stoi[ch]]], device=device)
            context = torch.cat([context[:, 1:], ix], dim=1)
    out = list(start_text)
    for _ in range(max_new_tokens):
        logits = model(context)[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        ix = torch.multinomial(probs, num_samples=1)
        out.append(itos[ix.item()])
        context = torch.cat([context[:, 1:], ix], dim=1)
    return "".join(out)


@torch.no_grad()
def generate_bpe(model, block_size, tokenizer, start_text, max_new_tokens, temperature):
    device = next(model.parameters()).device
    ids = tokenizer.encode(start_text).ids
    context = torch.zeros((1, block_size), dtype=torch.long, device=device)
    for tid in ids:
        ix = torch.tensor([[tid]], device=device)
        context = torch.cat([context[:, 1:], ix], dim=1)
    out_ids = list(ids)
    for _ in range(max_new_tokens):
        logits = model(context)[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        ix = torch.multinomial(probs, num_samples=1)
        out_ids.append(ix.item())
        context = torch.cat([context[:, 1:], ix], dim=1)
    return tokenizer.decode(out_ids)


def main():
    parser = argparse.ArgumentParser(description="TinyGPT (Sherlock Holmes) 텍스트 생성")
    parser.add_argument("prompt", help="시작 키워드/문구")
    parser.add_argument(
        "--checkpoint",
        default="tinygpt_sherlock.pt",
        help="char-level 체크포인트(기본값). BPE 체크포인트를 지정하면 자동으로 BPE 경로를 사용함",
    )
    parser.add_argument("--tokenizer", default="bpe_tokenizer.json", help="BPE 체크포인트에만 사용됨")
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    vocab_size, block_size = ckpt["vocab_size"], ckpt["block_size"]
    emb_dim, num_heads, num_layers = infer_architecture(ckpt["model_state_dict"])

    model = TinyGPT(vocab_size, block_size, emb_dim, num_heads, num_layers)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if "stoi" in ckpt:
        text = generate_char(model, block_size, ckpt["stoi"], ckpt["itos"], args.prompt, args.max_new_tokens, args.temperature)
    else:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(args.tokenizer)
        text = generate_bpe(model, block_size, tokenizer, args.prompt, args.max_new_tokens, args.temperature)

    print(text)


if __name__ == "__main__":
    main()
