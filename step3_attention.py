# MiniGPT - Step 3: one head of self-attention
# Run this in a new cell, after Steps 1 and 2
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)
block_size = 32   # now the model can look back 32 characters
batch_size = 32
n_embd = 32       # size of the vector for each character

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)    # what I contain
        self.query = nn.Linear(n_embd, head_size, bias=False)  # what I am looking for
        self.value = nn.Linear(n_embd, head_size, bias=False)  # what I will share
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k, q, v = self.key(x), self.query(x), self.value(x)
        weights = q @ k.transpose(-2, -1) * k.shape[-1] ** -0.5
        weights = weights.masked_fill(self.tril[:T, :T] == 0, float("-inf"))  # hide the future
        weights = F.softmax(weights, dim=-1)
        return weights @ v

class AttentionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embd)  # which character
        self.pos_emb = nn.Embedding(block_size, n_embd)    # which position
        self.head = Head(n_embd)
        self.out = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_emb(idx) + self.pos_emb(torch.arange(T))
        x = self.head(x)
        logits = self.out(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, -1), targets.reshape(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -block_size:])   # keep only the last 32
            probs = F.softmax(logits[:, -1, :], dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx

@torch.no_grad()
def average_loss(split):
    return sum(model(*get_batch(split))[1].item() for _ in range(200)) / 200

model = AttentionModel()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for step in range(5001):
    if step % 1000 == 0:
        print(f"step {step}: train {average_loss('train'):.3f}, val {average_loss('val'):.3f}")
    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

start = torch.zeros((1, 1), dtype=torch.long)
print(decode(model.generate(start, 300)[0].tolist()))
