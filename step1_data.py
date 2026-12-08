# MiniGPT - Step 1: prepare the data
import urllib.request
import torch

# 1. Download a small text dataset (Shakespeare, about 1 MB)
url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
urllib.request.urlretrieve(url, "input.txt")
with open("input.txt", encoding="utf-8") as f:
    text = f.read()
print("Total characters:", len(text))

# 2. Vocabulary: every unique character is one token
chars = sorted(set(text))
vocab_size = len(chars)
print("Vocabulary size:", vocab_size)

# 3. Encode (text -> numbers) and decode (numbers -> text)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(ids):
    return "".join(itos[i] for i in ids)

print(encode("hello"))
print(decode(encode("hello")))

# 4. Split: 90% for training, 10% for validation
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]

# 5. Batches: x is the input, y is the same text shifted by one character
block_size = 8   # characters the model sees at once
batch_size = 4   # sequences processed together

def get_batch(split):
    d = train_data if split == "train" else val_data
    starts = torch.randint(len(d) - block_size, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in starts])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in starts])
    return x, y

xb, yb = get_batch("train")
print("Input:\n", xb)
print("Target:\n", yb)
