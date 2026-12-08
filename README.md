
# MiniGPT: a small GPT built from scratch

A character-level language model written in PyTorch. It reads text one character at a time and learns to predict the next one. Trained on Tiny Shakespeare (about 1.1 million characters, 65 unique).

This is a learning project, following Andrej Karpathy's video "Let's build GPT: from scratch, in code, spelled out".

## Results

| Model | Validation loss |
|---|---|
| Bigram | about 2.4 (training batch loss) |
| One self-attention head | 2.39 |
| Small Transformer (about 210K parameters) | 1.77 |
| Final MiniGPT (about 2.7M parameters) | 1.52 |

Final training loss was 1.23. Validation loss levelled off near 1.52, which shows the start of overfitting.

## Final model

- Context length: 128 characters
- Embedding size: 192
- 6 Transformer blocks, 6 attention heads each
- Dropout: 0.2
- Optimizer: AdamW, learning rate 6e-4
- 5000 training steps, batch size 64, on a Google Colab T4 GPU

## Files

| File | What it covers |
|---|---|
| `step1_data.py` | Tokenization, train/validation split, batches |
| `step2_bigram.py` | Bigram language model |
| `step3_attention.py` | Single-head self-attention |
| `step4_transformer.py` | Multi-head attention and Transformer blocks |
| `step5_final.py` | Complete final model |

## How to run

Open Google Colab, select a T4 GPU (Runtime > Change runtime type), paste `step5_final.py` into a cell and run it.

Steps 1 to 4 are meant to be run in order, in separate cells of one notebook.

## Sample output

Prompt: `ROMEO:`

```
ROMEO:
That your majesty honour gifts our guests
To your virtue doisgor hands you, bastard to
Will the bow.

LADY ANNE:
I am the interrupe: good age him: then suffering
And medward that in the cord spoke of feast:
```

## Limitations

The model learns the style and spelling of the plays, but its sentences often have no real meaning.
