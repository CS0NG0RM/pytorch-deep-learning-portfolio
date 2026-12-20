# Transformers and natural language processing

[Back to portfolio overview](README.md)

## Text classification

I worked with word embeddings and different pooling strategies before fine-tuning DistilBERT on an imbalanced recipe dataset of roughly 143,000 examples.

| Approach | Recorded validation F1 |
|---|---:|
| Mean pooling | 91.5% |
| EmbeddingBag | 91.2% |
| Sum pooling | 91.1% |
| Max pooling | 90.8% |
| DistilBERT, partial fine-tuning | 91.9% |
| DistilBERT, full fine-tuning | 93.4% |

Mean pooling gave a useful simple baseline alongside DistilBERT. The notebook logs label the metric F1, but the supplied evaluation helper does not expose whether it uses macro, weighted or another averaging convention. The small differences between pooling methods may reflect run-to-run variation; repeated runs would be needed to rank them reliably.

Mean pooling needs to account for padding; otherwise the same document can obtain a different representation depending on the other documents in its batch.

```python
import torch
from torch import nn

embedding = nn.Embedding(vocab_size, 128, padding_idx=0)
head = nn.Linear(128, num_classes)

valid = token_ids.ne(0).unsqueeze(-1)
vectors = embedding(token_ids)
pooled = (vectors * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
logits = head(pooled)
```

### Request dispatcher

The intent-classification assignment used 26,238 augmented instructions across five classes. I used weighted cross-entropy to reduce the influence of frequent classes. In one three-epoch run, validation F1 (averaging convention not specified in the saved notebook) was approximately 0.75, 0.81 and 0.79. The lowest validation loss occurred in the third epoch, but the highest F1 occurred in the second. This made the choice of checkpoint metric particularly relevant.

## Attention from first principles

I implemented the scaled dot-product attention operation using separate query, key and value projections.

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V.
$$

For two scaled scores of 2 and 0, the softmax weights are about 0.88 and 0.12. If the values are 10 and 2, the attention output is about 9.05. The scale limits large dot products before softmax, and the final multiplication combines value content.

```python
import math

def scaled_attention(q, k, v, blocked=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if blocked is not None:
        scores = scores.masked_fill(blocked, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights
```

Every query needs at least one valid key. A blocked position has zero attention weight after softmax.

In the toy attention experiment, the same word occurred at positions 0 and 3. Without positional embeddings, both positions had identical representations and attention rows. Adding positional information allowed the model to distinguish them.

## Language modeling and causal attention

I trained two models on overlapping Shakespeare text windows. The first predicted only the token after a known context, while the second predicted the next token at every position using a causal Transformer. In the first model, full attention within the known context does not expose the external target. In the second, the causal mask is essential to prevent leakage from later positions.

| Model | Epochs | Initial training loss | Final training loss |
|---|---:|---:|---:|
| Single-target self-attention | 5 | 5.66 | 3.68 |
| Causal Transformer decoder | 5 | 4.48 | 3.28 |

The models used different vocabularies and training configurations, so their loss values are presented for each run separately.

The second model used four causal blocks, eight attention heads, embedding dimension 256 and approximately 6.24 million parameters. Its generation at temperature 0.3 began:

> to be or not,
> And I am.
> But, my lord!
> How now! what news?

It learned some dialogue structure and punctuation, although its longer continuations were not consistently coherent.

The training setup shifts the targets by one token:

```python
inputs = tokens[:, :-1]
targets = tokens[:, 1:]
logits = model(inputs)
loss = torch.nn.functional.cross_entropy(
    logits.reshape(-1, logits.size(-1)),
    targets.reshape(-1),
    ignore_index=pad_id,
)
```

The model uses causal attention in its forward pass, while ignoring padding in both attention and the training loss. Causality and padding are separate constraints.

## English-German translation

I selected English-German for the encoder-decoder assignment. The source corpus contained roughly 320,000 sentence pairs, of which 150,000 were prepared for the exercise.

The architecture used separate source and target vocabularies, positional encoding, three encoder layers and three decoder layers with a shared embedding dimension of 256. The actual model contained 12,075,464 parameters.

What interested me most was how self-attention and cross-attention work together:

- Encoder self-attention contextualizes the source sentence.
- Decoder self-attention sees the earlier target tokens but not future ones.
- Cross-attention uses decoder queries with keys and values from the encoder.

A batch of 64 source sentences of length 40 produced encoder memory of shape (64, 40, 256). The target prefix had 39 positions, and the output logits had shape (64, 39, 11976), matching the German vocabulary.

A compact forward-pass example using precomputed token and position embeddings:

```python
def translation_logits(src, tgt, src_emb, tgt_emb):
    src_padding = src.eq(0)
    tgt_padding = tgt.eq(0)
    length = tgt.size(1)
    causal = torch.ones(
        length, length, dtype=torch.bool, device=tgt.device
    ).triu(diagonal=1)

    memory = encoder(src_emb, src_key_padding_mask=src_padding)
    decoded = decoder(
        tgt_emb, memory,
        tgt_mask=causal,
        tgt_key_padding_mask=tgt_padding,
        memory_key_padding_mask=src_padding,
    )
    return vocab_head(decoded)
```

The first recorded epoch reached training loss 2.41 and validation loss 1.59. Validation loss can be lower because training loss is averaged while the model is still improving and training uses dropout, which is disabled during evaluation.

Building this model helped connect the tensor shapes, padding masks, causal attention and vocabulary projection to a single sequence-to-sequence pipeline.

---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
