# GPT_from_scratch

# GPT from scratch (character level)

A small decoder-only Transformer in a single PyTorch file, [`gpt.py`](https://github.com/karpathy/ng-video-lecture/blob/master/gpt.py). It trains on Tiny Shakespeare one character at a time, then generates new Shakespeare-like text. The code is from Andrej Karpathy's [ng-video-lecture](https://github.com/karpathy/ng-video-lecture) repository, which accompanies his lecture on building GPT from scratch.

## Features

- Character-level tokenizer
- Token and learned position embeddings
- Masked multi-head self-attention
- Feed-forward layers, residual connections and pre-norm LayerNorm
- Dropout, AdamW and periodic train/validation loss estimates

## Requirements

- Python 3
- PyTorch
- A CUDA GPU is strongly recommended

## Quick start

```bash
pip install torch
wget https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
python gpt.py
```

On macOS without `wget`, use `curl -O` with the same URL. Run the script from the folder that contains `input.txt`.

The script prints the parameter count, reports losses every 500 steps, and prints 500 generated characters after training.

## Architecture

```
characters -> token embedding + position embedding
           -> 6 x Block:
                  x = x + MultiHeadAttention(LayerNorm(x))
                  x = x + FeedForward(LayerNorm(x))
           -> LayerNorm -> Linear -> next-character logits
```

| Class | Role |
|---|---|
| `Head` | One head of masked self-attention |
| `MultiHeadAttention` | Runs heads in parallel, concatenates and projects |
| `FeedFoward` (spelled this way in the code) | Two-layer MLP with ReLU, 4x inner width |
| `Block` | Attention followed by feed-forward |
| `GPTLanguageModel` | Full model, loss and text generation |

## Hyperparameters

Edit these at the top of `gpt.py`.

| Name | Default | Meaning |
|---|---|---|
| `batch_size` | 64 | Sequences per step |
| `block_size` | 256 | Maximum context length |
| `max_iters` | 5000 | Training steps |
| `eval_interval` | 500 | Steps between loss reports |
| `eval_iters` | 200 | Batches averaged per loss estimate |
| `learning_rate` | 3e-4 | AdamW learning rate |
| `n_embd` | 384 | Embedding size |
| `n_head` | 6 | Attention heads per block |
| `n_layer` | 6 | Number of blocks |
| `dropout` | 0.2 | Dropout probability |

With the 65-character Tiny Shakespeare vocabulary, the model has about 10.8 million parameters.

## Results

In the lecture, this configuration reaches a validation loss of about 1.48 in roughly 15 minutes on an A100 GPU. Your results and timing may differ. The output looks like Shakespeare but mostly doesn't make sense.

## Running on CPU or Mac

The script uses CUDA if available and otherwise the CPU, where the default settings are very slow. For a quick trial, try smaller values:

```python
batch_size = 32
block_size = 64
max_iters = 2000
n_embd = 128
n_head = 4
n_layer = 4
```

Expect lower-quality text.

## Limitations

- The model is not saved. To keep it, add `torch.save(model.state_dict(), 'gpt.pt')` after the training loop.
- Generation has no KV cache, so it recomputes the whole context for each new character.
- It only continues text. It is not a chat model.

## Credits

Code by [Andrej Karpathy](https://github.com/karpathy). For a fuller training codebase, see [nanoGPT](https://github.com/karpathy/nanoGPT).
