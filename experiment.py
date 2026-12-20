"""The Loss of 0 -- experiment.

Trains a small decoder-only transformer on character-level next-token
prediction, then measures the summed cross-entropy loss as the number of
scored (predicted) positions is reduced to zero.

Run:  python experiment.py
Writes results.json next to this file.
"""
import json
import math
import platform
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 0
CONTEXT = 32
D_MODEL = 64
N_HEAD = 4
N_LAYER = 2
BATCH = 32
STEPS = 300
LR = 3e-3
IGNORE = -100

# Shakespeare, Sonnet 18 (public domain).
TEXT = """Shall I compare thee to a summer's day?
Thou art more lovely and more temperate:
Rough winds do shake the darling buds of May,
And summer's lease hath all too short a date;
Sometime too hot the eye of heaven shines,
And often is his gold complexion dimm'd;
And every fair from fair sometime declines,
By chance or nature's changing course untrimm'd;
But thy eternal summer shall not fade,
Nor lose possession of that fair thou ow'st;
Nor shall death brag thou wander'st in his shade,
When in eternal lines to time thou grow'st:
So long as men can breathe or eyes can see,
So long lives this, and this gives life to thee.
"""


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D_MODEL)
        self.attn = nn.MultiheadAttention(D_MODEL, N_HEAD, batch_first=True)
        self.ln2 = nn.LayerNorm(D_MODEL)
        self.mlp = nn.Sequential(
            nn.Linear(D_MODEL, 4 * D_MODEL), nn.GELU(), nn.Linear(4 * D_MODEL, D_MODEL)
        )

    def forward(self, x, causal):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=causal, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.tok = nn.Embedding(vocab, D_MODEL)
        self.pos = nn.Embedding(CONTEXT, D_MODEL)
        self.blocks = nn.ModuleList(Block() for _ in range(N_LAYER))
        self.ln = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, vocab)

    def forward(self, x):
        t = x.shape[1]
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
        h = self.tok(x) + self.pos(torch.arange(t))
        for b in self.blocks:
            h = b(h, causal)
        return self.head(self.ln(h))


def loss_of(model, x, y, reduction):
    logits = model(x)
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        y.reshape(-1),
        ignore_index=IGNORE,
        reduction=reduction,
    )


def grad_norm(model):
    sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            sq += float((p.grad ** 2).sum())
    return math.sqrt(sq)


def main():
    torch.manual_seed(SEED)
    chars = sorted(set(TEXT))
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in TEXT])
    vocab = len(chars)

    model = Transformer(vocab)
    n_params = sum(p.numel() for p in model.parameters())

    # Fixed evaluation batch: every full window, in order.
    starts = torch.arange(0, len(data) - CONTEXT - 1, 8)
    ex = torch.stack([data[s : s + CONTEXT] for s in starts])
    ey = torch.stack([data[s + 1 : s + CONTEXT + 1] for s in starts])
    n_pos = ey.numel()

    def evaluate(tag):
        model.eval()
        with torch.no_grad():
            full_sum = float(loss_of(model, ex, ey, "sum"))
        # Fixed random order in which positions are removed from scoring.
        order = torch.randperm(n_pos, generator=torch.Generator().manual_seed(SEED))
        sweep = []
        counts = sorted({round(n_pos * f) for f in
                         (1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01)}
                        | {1, 0}, reverse=True)
        for k in counts:
            y = torch.full((n_pos,), IGNORE)
            y[order[:k]] = ey.reshape(-1)[order[:k]]
            with torch.no_grad():
                s = float(loss_of(model, ex, y.reshape(ey.shape), "sum"))
            sweep.append({"predicted": k, "sum_loss": s})

        # The zero-prediction case, with gradients.
        y0 = torch.full_like(ey, IGNORE)
        model.zero_grad()
        zero_sum = loss_of(model, ex, y0, "sum")
        zero_sum.backward()
        g0 = grad_norm(model)
        with torch.no_grad():
            zero_mean = float(loss_of(model, ex, y0, "mean"))

        model.zero_grad()
        full = loss_of(model, ex, ey, "sum")
        full.backward()
        gfull = grad_norm(model)
        model.zero_grad()

        return {
            "tag": tag,
            "positions": n_pos,
            "full_sum_loss": full_sum,
            "full_mean_loss": full_sum / n_pos,
            "full_grad_norm": gfull,
            "zero_sum_loss": float(zero_sum.detach()),
            "zero_sum_is_exactly_zero": float(zero_sum.detach()) == 0.0,
            "zero_mean_loss": "nan" if math.isnan(zero_mean) else zero_mean,
            "zero_grad_norm": g0,
            "sweep": sweep,
        }

    before = evaluate("untrained")

    # Ordinary training, every position predicted.
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    gen = torch.Generator().manual_seed(SEED)
    curve = []
    model.train()
    for step in range(1, STEPS + 1):
        ix = torch.randint(0, len(data) - CONTEXT - 1, (BATCH,), generator=gen)
        x = torch.stack([data[i : i + CONTEXT] for i in ix])
        y = torch.stack([data[i + 1 : i + CONTEXT + 1] for i in ix])
        loss = loss_of(model, x, y, "mean")
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step == 1 or step % 10 == 0:
            curve.append({"step": step, "mean_loss": float(loss.detach())})

    after = evaluate("trained")

    # "Training" with zero predicted positions: do the weights move?
    snapshot = [p.detach().clone() for p in model.parameters()]
    sgd = torch.optim.SGD(model.parameters(), lr=LR)
    silent_losses = []
    model.train()
    for _ in range(20):
        ix = torch.randint(0, len(data) - CONTEXT - 1, (BATCH,), generator=gen)
        x = torch.stack([data[i : i + CONTEXT] for i in ix])
        y = torch.full((BATCH, CONTEXT), IGNORE)
        loss = loss_of(model, x, y, "sum")
        sgd.zero_grad()
        loss.backward()
        sgd.step()
        silent_losses.append(float(loss.detach()))
    moved = max(float((p.detach() - s).abs().max()) for p, s in zip(model.parameters(), snapshot))

    results = {
        "config": {
            "seed": SEED, "context": CONTEXT, "d_model": D_MODEL, "n_head": N_HEAD,
            "n_layer": N_LAYER, "batch": BATCH, "steps": STEPS, "lr": LR,
            "vocab": vocab, "parameters": n_params, "corpus_chars": len(data),
            "torch": torch.__version__, "python": platform.python_version(),
            "device": "cpu",
        },
        "training_curve": curve,
        "untrained": before,
        "trained": after,
        "silent_training": {
            "steps": len(silent_losses),
            "losses": silent_losses,
            "all_exactly_zero": all(v == 0.0 for v in silent_losses),
            "max_weight_change": moved,
        },
    }
    out = Path(__file__).with_name("results.json")
    out.write_text(json.dumps(results, indent=2))

    print(f"parameters:                     {n_params}")
    print(f"scored positions (full):        {n_pos}")
    for r in (before, after):
        print(f"[{r['tag']}] full sum loss:   {r['full_sum_loss']!r}  (mean {r['full_mean_loss']:.4f})")
        print(f"[{r['tag']}] zero-pred sum:   {r['zero_sum_loss']!r}  exactly zero: {r['zero_sum_is_exactly_zero']}")
        print(f"[{r['tag']}] zero-pred mean:  {r['zero_mean_loss']}")
        print(f"[{r['tag']}] grad norm full / zero: {r['full_grad_norm']:.4f} / {r['zero_grad_norm']!r}")
    print(f"silent training all zero:       {results['silent_training']['all_exactly_zero']}")
    print(f"max weight change (silent):     {moved!r}")


if __name__ == "__main__":
    main()
