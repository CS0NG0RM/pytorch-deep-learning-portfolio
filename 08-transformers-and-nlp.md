# Transformers and natural language processing

I worked through attention, sequence representations, causal masking and the encoder-decoder architecture, connecting these components to text classification, generation and translation.

[Back to portfolio overview](README.md)

## Natural language processing with PyTorch

Text requires conversion into a representation that a neural network can process.

1. Tokenization divides text into words, subwords or other units and maps them to vocabulary IDs.
2. Padding supports rectangular batch tensors; attention masks distinguish relevant tokens from padding.
3. Embedding layers map discrete IDs into continuous vectors.
4. A classifier turns those representations into task-specific predictions.

### Embeddings and basic text classifiers

GloVe embeddings illustrate how distributional information can encode semantic relationships. Cosine similarity measures directional similarity in embedding space, while PCA and t-SNE can help visualize high-dimensional representations (their two-dimensional layouts do not preserve all original relationships).

A basic text classifier can pool token embeddings into a document vector. Mean pooling compensates for variable length; sum pooling retains scale information; max pooling selects strong dimensions. EmbeddingBag performs pooling over variable-length token sequences without constructing explicitly padded embedding matrices in the same way as a simple manual implementation.

The recipe-text classification experiments used 142,915 imbalanced examples. Recorded validation F1 scores were:

| Architecture / pooling | F1 |
|---|---:|
| Mean pooling | 92% |
| EmbeddingBag | 91% |
| Sum pooling | 91% |
| Max pooling | 91% |
| DistilBERT, full fine-tuning | 93% |
| DistilBERT, partial fine-tuning | 92% |

These results come from lab runs with differing setups; the table is descriptive, not an isolated architecture benchmark.

A simple text classifier can pool embeddings while excluding padding. This example operates on a batch of token IDs, using index zero as padding:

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

The denominator counts actual tokens rather than the padded sequence length. This prevents a document's representation from changing merely because it shares a batch with a longer document.

### Transformer fine-tuning

DistilBERT is a compact pretrained transformer with six encoder layers. Its token representations incorporate context through attention. Fine-tuning allows the network to adapt to a specific classification task.

Key practices:

- Load a compatible tokenizer and pretrained model.
- Configure task-specific class labels and the classification head.
- Freeze lower encoder layers when computational resources are limited.
- Leave the appropriate upper transformer layers and task head trainable.
- Use smaller learning rates than are typical for training a randomly initialized head from scratch.
- Evaluate on held-out data before selecting a training configuration.

### Practical project: AI-powered request dispatcher

The exercise classified 26,238 augmented Dolly-style instructions into five intent categories: question answering, classification, information distillation, brainstorming and creative writing.

I used weighted cross-entropy to reduce the influence of frequent classes relative to rarer ones.

The experiment helped me understand why checkpoint selection should follow the actual objective (such as macro F1 for an imbalanced task), not simply the lowest loss or final epoch.

## Specialized approaches to NLP

This module moves beyond using a pretrained transformer as a black box. The focus is to understand how attention, positional information, normalization, residual paths and feed-forward networks combine to produce contextual representations, and ultimately to use them for classification, generation and translation.

### Transformer architecture and sequence order

Recurrent models process tokens through successive hidden states; standard transformer self-attention instead provides direct interactions between token positions and allows parallel computation across a known training sequence. Autoregressive generation still requires sequential token selection.

| Architecture | Attention behavior | Typical task |
|---|---|---|
| Encoder-only (e.g. BERT) | Bidirectional self-attention over input tokens | Classification, entity recognition, extractive question answering |
| Decoder-only (e.g. GPT) | Causal self-attention over available prefix | Language modeling and autoregressive generation |
| Encoder-decoder (e.g. T5) | Encoder self-attention, masked decoder self-attention and cross-attention | Translation and other sequence-to-sequence tasks |

Attention alone does not distinguish absolute sequence positions: without positional information or a position-dependent mask, reordering the sequence correspondingly reorders its outputs. Learned positional embeddings, sinusoidal encodings and relative-position mechanisms supply different ways to represent order. The ability to distinguish subject from object, for example, is essential even when the vocabulary is unchanged.

### Self-attention from first principles

Given an input tensor X of shape (B, T, D), separate learned linear projections produce queries, keys and values. Queries represent the features a position uses to retrieve information; keys determine compatibility; values provide the content that is combined.

$$
Q=XW_Q,\quad K=XW_K,\quad V=XW_V
$$

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V.
$$

For single-head self-attention with d_k = D, the score tensor and attention tensor have shape (B, T, T); output representations have shape (B, T, D). Each row of undropped softmax attention sums to one. The scaling factor helps avoid excessively large dot products and prematurely saturated softmax. Multi-head attention projects into several subspaces, computes attention separately and combines their outputs through an output projection. With D = 768 and 12 heads, each head has dimension 64.

As a small numerical example, two scaled attention scores of 2 and 0 produce softmax weights of approximately 0.881 and 0.119. If their corresponding scalar values are 10 and 2, the attention output is about 9.05. Attention is therefore a weighted combination of value content, not simply a selection of the highest-scoring token. With a causal mask, a forbidden position instead receives a score of negative infinity before softmax, giving it zero weight.

An independent illustrative computation, assuming already projected tensors:

```python
import math
import torch

def scaled_attention(q, k, v, blocked=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
    if blocked is not None:
        scores = scores.masked_fill(blocked, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights
```

Every query must have at least one valid key to avoid undefined softmax over a fully masked row. Mask conventions vary by API; in the example, True means blocked. Naively materialized attention score matrices grow quadratically with sequence length, a significant systems constraint for long documents.

### Practical lab - attention from scratch and language modeling

The first attention experiment starts with five simple sentences and an 11-token vocabulary, including padding and unknown-token markers. A lowercase, regex-based tokenizer maps words to IDs; sliding windows of four input tokens predict the immediately following token. Only two training pairs are long enough to form these windows.

A manually implemented attention layer uses three bias-free linear projections, scaled dot-product scores, softmax and weighted aggregation. For the five-token example, the input shape was (1, 5, 2), producing a 5 x 5 attention matrix. The repeated token at positions 0 and 3 had identical initial embeddings, identical attention rows and identical contextual outputs without positional information. This is a concrete demonstration of why position must be represented.

I then added learned position embeddings and a vocabulary projection. The toy model learned its few training examples, demonstrating next-token prediction rather than language understanding.

#### Larger experiment: Shakespeare next-token prediction

I trained a next-token predictor on overlapping windows of Shakespeare text. The model uses token and position embeddings, self-attention over the known context and a vocabulary head at the last position. Because only the external next token is predicted, unrestricted attention within the existing context does not expose the target. Causal masking becomes essential if the model predicts every position in parallel.

Training loss decreased and the generated text began resembling the corpus structure. This was a qualitative demonstration, not a held-out language-quality benchmark. A separate corpus split and perplexity evaluation would be needed to compare models properly.

### Transformer encoder blocks

An encoder refines each token while retaining the shape (batch, sequence, embedding). The custom lab implementation uses a pre-normalization arrangement:

$$
Z=X+\mathrm{MHA}(\mathrm{LN}(X),\mathrm{LN}(X),\mathrm{LN}(X))
$$

$$
Y=Z+\mathrm{FFN}(\mathrm{LN}(Z)).
$$

The feed-forward network expands each token representation, applies a nonlinear activation, and projects back to D dimensions. This separates inter-token information exchange (attention) from intra-token feature transformation (feed-forward network).

Layer normalization calculates the mean and variance across the feature dimension of each token independently. Per-dimension trainable scale and bias restore representational flexibility after normalization. Residual connections preserve the input contribution and provide a more direct route for gradients, connecting this architecture conceptually to the residual CNNs studied earlier.

The encoder notebook implements fixed sinusoidal positional encoding:

$$
PE(p,2i)=\sin\left(\frac{p}{10000^{2i/D}}\right),\quad PE(p,2i+1)=\cos\left(\frac{p}{10000^{2i/D}}\right).
$$

The precomputed encoding is registered as a buffer rather than a trainable parameter, and sliced to match the sequence length. Registered buffers follow device transfers and are included in the model state by default. This differs from the learned position embeddings used in the attention lab.

The pre-normalization encoder pattern can be expressed using the same PyTorch modules that appeared in the lecture:

```python
encoder_layer = nn.TransformerEncoderLayer(
    d_model=256,
    nhead=8,
    dim_feedforward=512,
    batch_first=True,
    norm_first=True,
)
encoder = nn.TransformerEncoder(encoder_layer, num_layers=3)

memory = encoder(
    token_embeddings + position_embeddings,
    src_key_padding_mask=token_ids.eq(0),
)
```

The embeddings have shape (batch, sequence, 256). The encoder returns the same shape, but with context-dependent representations rather than independent token embeddings.

### Practical lab - IMDB sentiment classification with transformer encoders

I examined a sentiment classifier built using explicitly assembled encoder blocks and compared its design with PyTorch's TransformerEncoder. Token embeddings, positional encoding and padding masks produce contextual representations, which a classifier maps to positive or negative labels. A useful evaluation would hold tokenization, data splits and training settings fixed so the comparison isolates the architecture.

### Decoder-only transformers and causal language modeling

A decoder-only network uses masked self-attention, residual connections, normalization and a position-wise feed-forward network. It does not need the encoder-memory cross-attention module found in a sequence-to-sequence decoder. PyTorch's encoder-layer building blocks can therefore be reused with a causal mask to construct a decoder-only network.

During training, a sequence provides next-token targets at every position. The input and target sequences are offset by one token. A causal mask prevents a query at position i from accessing keys at later positions j > i. This makes parallel supervision across positions possible without leaking future target tokens into each query.

For example, the input tokens "The cat chased the" have the shifted targets "cat chased the dog".

For additive masking, the mask is zero on and below the diagonal and negative infinity above it. Adding it to the scaled dot-product scores before softmax gives future positions zero attention weight.

The model produces a logit for every vocabulary entry at every input position. With B batches, T tokens and V vocabulary entries, the output shape is (B, T, V). During training, flatten the batch and sequence dimensions for cross-entropy, while ignoring padding targets where applicable. During autoregressive inference, use only the last position's logits to sample or select the next token, append it to the context and repeat.

```python
inputs = tokens[:, :-1]
targets = tokens[:, 1:]
logits = model(inputs)
loss = torch.nn.functional.cross_entropy(
    logits.reshape(-1, logits.size(-1)),
    targets.reshape(-1),
    ignore_index=pad_id
)
```

The example assumes a model whose forward method enforces causal attention. This is illustrative rather than an exact copy of the course implementation.

### Practical lab - building a Shakespeare decoder

I implemented a decoder-only model using TransformerEncoder layers with causal and padding masks. It used token embeddings, sinusoidal positional encoding, masked attention, a feed-forward network and vocabulary projection. Unlike the earlier single-target model, it predicts all next-token targets in a sequence during training.

The decoder had four layers, eight heads and a 256-dimensional embedding. At inference, sampling from the final position and appending the selected token repeatedly produces a continuation. Temperature controls the sharpness of the probability distribution. The experiment demonstrated autoregressive generation; a held-out perplexity or quality benchmark was not available.

### Encoder-decoder transformers - sequence-to-sequence learning

An encoder-decoder Transformer combines bidirectional analysis of the source sequence with causal generation of a separate target sequence. Unlike the decoder-only language model above, the target-side decoder has a dedicated cross-attention sublayer.

| Attention operation | Queries | Keys and values | Visibility |
|---|---|---|---|
| Encoder self-attention | Source states | Source states | All non-padding source positions |
| Decoder masked self-attention | Target states | Target states | Current and earlier non-padding target positions |
| Decoder cross-attention | Contextual target states | Encoder memory | All non-padding source positions |

For source length S and target length T, the cross-attention score matrix has shape T x S per sample and head. It need not be square. The attention weights are obtained from the scaled query-key dot product followed by softmax; multiplying by the values produces the contextual update. Residual connections, normalization and position-wise feed-forward layers refine the representations. A decoder layer for an encoder-decoder model has two attention sublayers; an encoder layer has one.

The encoder processes the English sequence into contextual memory. The decoder uses masked self-attention on the German prefix and cross-attention to the encoder memory before projecting to German vocabulary logits.

Source padding masks prevent attention to padded source keys, and target padding masks exclude padded target keys. The causal target mask prevents future-token leakage. Cross-attention does not need a causal source mask: the source is known before translation starts. Its padding mask must still be passed through.

Training uses teacher forcing: given a target sequence beginning with a start marker, input tokens and target labels are shifted by one. Cross-entropy is calculated from raw vocabulary logits, ignoring padding indices. During inference, an initial start token is repeatedly extended by a predicted token until the end marker or a length limit. A decoder-only model can also perform translation via prompting, but encoder-decoder models provide an explicit, reusable source representation.

#### Practical assignment - English-German translation system

I selected English-to-German translation and worked with a corpus of roughly 320,000 sentence pairs. The model used separate source and target vocabularies, positional encoding, three encoder layers and three decoder layers with a shared embedding dimension. Padding masks prevent attention to padded tokens, while the causal mask prevents the decoder from reading future target tokens.

The instantiated model had about 12 million trainable parameters. For a batch of 64 source sequences of length 40, the decoder received 39 target positions and produced logits over roughly 12,000 German vocabulary entries at each position. This was a useful exercise in tracking tensor dimensions across components. Training quality would need to be assessed with held-out translations, not just a successful forward pass.

The translation model brought the masking and attention concepts together. This compact forward-pass example assumes that source and target embeddings (including position information) and the encoder, decoder and output head are already defined for the translation model.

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

Here the decoder is an `nn.TransformerDecoder`, and the head maps its hidden states to German vocabulary logits. The triangular mask limits target-side attention; source padding is also propagated to cross-attention. This is the integration pattern I learned from the assignment, rather than the full graded implementation.

#### Key technical takeaways and limitations

- Attention is a configurable information-routing operation. Changing the source of Q, K and V and the visibility mask changes the architecture's behavior.
- Model shape and parameter-count tests are useful integration checks but do not establish translation quality. Test causal invariance, mask propagation, handling of empty/padded inputs and end-token generation independently.
- Vocabulary construction preceded the random 90/10 split in this exercise. A stronger evaluation protocol splits first, builds vocabulary on training text only, and keeps any duplicates or near-duplicates together to limit leakage. The capped subset is not necessarily representative of the full corpus.
- Compare translation quality using held-out examples, suitable automatic metrics such as BLEU or chrF, and human evaluation of meaning and fluency. Training loss alone is insufficient.
- Modern production systems may use subword tokenization, beam search, cached decoding and more robust training and evaluation. These were not benchmarked here.
- The model is built by composing PyTorch blocks; it is not an independently implemented low-level Transformer or a pretrained multilingual translation system.

---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
