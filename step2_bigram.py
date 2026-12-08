# MiniGPT - Step 2: bigram language model
# Run this in a new cell, after Step 1
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1337)
batch_size = 32

class BigramModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # A 65 x 65 table: for each character, scores for the next character
        self.table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        logits = self.table(idx)              # (batch, time, vocab)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B * T, C), targets.view(B * T))
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            probs = F.softmax(logits[:, -1, :], dim=-1)     # last position only
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx

model = BigramModel(vocab_size)
start = torch.zeros((1, 1), dtype=torch.long)   # token 0 is a newline

print("BEFORE training:")
print(decode(model.generate(start, 200)[0].tolist()))

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

for step in range(3001):
    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 500 == 0:
        print(f"step {step}: loss {loss.item():.3f}")

print("AFTER training:")
print(decode(model.generate(start, 300)[0].tolist()))
