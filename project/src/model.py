"""Character-level GPT conditioned on three label tokens.

Sequence: <p:personality> <a:action> <r:relationship> <sep> c_1 ... c_n <eos>
The loss is computed only on the characters and <eos> (the labels are given, not predicted).
Generation starts from the 4 prefix tokens and uses a key-value cache.
"""
import json
import math

import torch
import torch.nn.functional as F
from torch import nn


class Vocab:
    def __init__(self, itos):
        self.itos = list(itos)
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.pad, self.unk = self.stoi["<pad>"], self.stoi["<unk>"]
        self.sep, self.eos = self.stoi["<sep>"], self.stoi["<eos>"]

    @classmethod
    def load(cls, path):
        return cls(json.loads(path.read_text())["itos"])

    def __len__(self):
        return len(self.itos)

    def prefix(self, personality, action, relationship):
        return [self.stoi[f"<p:{personality}>"], self.stoi[f"<a:{action}>"],
                self.stoi[f"<r:{relationship}>"], self.sep]

    def encode(self, row):
        chars = [self.stoi.get(ch, self.unk) for ch in row["text"]]
        return self.prefix(row["personality"], row["action"], row["relationship"]) + chars + [self.eos]

    def decode(self, ids):
        out = []
        for i in ids:
            if i == self.eos:
                break
            s = self.itos[i]
            out.append("?" if s.startswith("<") else s)
        return "".join(out)


class Attention(nn.Module):
    def __init__(self, d, n_head, dropout):
        super().__init__()
        self.n_head, self.dropout = n_head, dropout
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x, past=None):
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        q, k, v = (z.view(b, t, self.n_head, d // self.n_head).transpose(1, 2) for z in (q, k, v))
        if past is not None:
            k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=past is None and t > 1,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).reshape(b, t, d)), (k, v)


class Block(nn.Module):
    def __init__(self, d, n_head, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, n_head, dropout)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, past=None):
        a, kv = self.attn(self.ln1(x), past)
        x = x + self.drop(a)
        return x + self.drop(self.mlp(self.ln2(x))), kv


class GPT(nn.Module):
    def __init__(self, vocab_size, block_size, n_layer, n_head, d_model, dropout):
        super().__init__()
        self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(block_size, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(d_model, n_head, dropout) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight                 # weight tying
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, past=None, start=0):
        t = idx.shape[1]
        x = self.drop(self.tok(idx) + self.pos(torch.arange(start, start + t, device=idx.device)))
        new_past = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, None if past is None else past[i])
            new_past.append(kv)
        return self.head(self.ln_f(x)), new_past

    @torch.no_grad()
    def generate(self, prefixes, max_new, temperature=0.8, eos=None, generator=None):
        """prefixes: (B, P) tensor of label prefixes. Returns a list of generated id lists."""
        self.eval()
        logits, past = self(prefixes)
        pos = prefixes.shape[1]
        out = [[] for _ in range(prefixes.shape[0])]
        done = torch.zeros(prefixes.shape[0], dtype=torch.bool)
        for _ in range(min(max_new, self.block_size - pos)):
            probs = F.softmax(logits[:, -1] / temperature, dim=-1)
            nxt = torch.multinomial(probs, 1, generator=generator)
            for i in range(len(out)):
                if not done[i]:
                    out[i].append(int(nxt[i]))
            done |= nxt[:, 0] == eos
            if bool(done.all()):
                break
            logits, past = self(nxt, past, start=pos)
            pos += 1
        return out


def n_params(model):
    return sum(p.numel() for p in model.parameters())
