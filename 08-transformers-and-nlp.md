# Transformers and natural language processing

I worked through attention, sequence representations, causal masking and the encoder-decoder architecture, connecting these components to text classification, generation and translation.

[Documentation index](README.md) · [Portfolio overview](../README.md)

## Module 3 — Natural language processing with PyTorch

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
| Mean pooling | 91.50% |
| EmbeddingBag | 91.22% |
| Sum pooling | 91.06% |
| Max pooling | 90.80% |
| DistilBERT, full fine-tuning | 93.36% |
| DistilBERT, partial fine-tuning | 91.86% |

These results come from lab runs with differing setups; the table is descriptive, not an isolated architecture benchmark.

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

The class-weight values recorded in the notebook were 0.3995, 1.3156, 1.1144, 1.6934 and 4.0211 respectively. Weighting cross-entropy reduced the influence of highly frequent classes relative to rarer ones.

The first three-epoch run showed:

| Epoch | Validation loss | Validation accuracy | Validation F1 |
|---:|---:|---:|---:|
| 1 | 0.5207 | 76.24% | 0.7494 |
| 2 | 0.4431 | 82.18% | 0.8105 |
| 3 | 0.4088 | 79.71% | 0.7885 |

The target was loss below 0.7 and F1 above 0.8. Epoch two met both targets, but the final epoch missed the F1 threshold despite having lower loss. The first autograder attempt therefore failed the performance criterion. A subsequent shortened run recorded F1 of 0.8426 in its first epoch; its final metrics were not preserved and the model initialization was not independently verified. The course was later completed.

The lesson is to select checkpoints against the actual objective, not simply the final epoch or the lowest loss. Reinitialize models and control seeds when comparing configurations.

## Module 3 — Specialized approaches to NLP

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

```text
Q = X W_Q
K = X W_K
V = X W_V
S = Q Kᵀ / sqrt(d_k)
A = softmax(S, along the key dimension)
Y = A V
```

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

### Practical lab — attention from scratch and language modeling

The executed notebook `C3M3_Lab_1_attention (1).ipynb` starts with five simple sentences and an 11-token vocabulary, including padding and unknown-token markers. A lowercase, regex-based tokenizer maps words to IDs; sliding windows of four input tokens predict the immediately following token. Only two training pairs are long enough to form these windows.

A manually implemented attention layer uses three bias-free linear projections, scaled dot-product scores, softmax and weighted aggregation. For the five-token example, the input shape was (1, 5, 2), producing a 5 × 5 attention matrix. The repeated token at positions 0 and 3 had identical initial embeddings, identical attention rows and identical contextual outputs without positional information. This is a concrete demonstration of why position must be represented.

For instance, one saved random-weight attention row assigned approximately 0.26, 0.42, 0.02, 0.26 and 0.04 to the five positions. These are numerical weights of an untrained example, not proof that the model recognized grammar or semantic relationships.

The next-token model adds learned position embeddings to trainable token vectors, applies the custom single-head attention and projects the final context representation to vocabulary logits. With embedding dimension 8, Adam at 0.01 and cross-entropy, the recorded training loss declined from 2.3780 to 0.5258 over 25 epochs. Greedy generation completed the example with the expected token. Since the sample has only two training windows and no held-out evaluation, this demonstrates learning the training examples rather than general-purpose language understanding.

#### Larger experiment: Shakespeare next-token prediction

The notebook then uses a locally available Tiny Shakespeare text. The tokenizer preserves case, punctuation, contractions and line breaks through a special newline token. The training data is made from overlapping windows over the entire token sequence.

| Configuration | Recorded value |
|---|---:|
| Vocabulary | 14,300 |
| Context window | 25 tokens |
| Input-target training pairs | 293,574 |
| Batch size | 128 |
| Embedding dimension | 768 |
| Attention heads | 12 |
| Attention dropout | 0.1 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Training epochs | 5 |

The architecture consists of token and position embeddings, one multi-head self-attention module, selection of the last context position and a linear vocabulary head. It is an attention-based next-word predictor, not a fully stacked GPT-like decoder. The context contains only tokens preceding the target; unrestricted attention within that known context does not expose the external next-token target. If the architecture were instead trained to predict the next token at every position simultaneously, causal masking would be required.

| Epoch | Recorded average training loss |
|---:|---:|
| 1 | 5.6564 |
| 2 | 5.0157 |
| 3 | 4.4627 |
| 4 | 3.9058 |
| 5 | 3.6843 |

The decrease of approximately 34.9% from epoch one demonstrates optimization of the training objective. The saved generation before training was fragmented and repetitive. After training, temperature-based sampling produced more recognizable theatrical wording and punctuation, but the result remained incoherent in places. No held-out loss, perplexity or quality benchmark was recorded. Overlapping windows from a single corpus make leakage-aware splitting essential for an independent evaluation.

The generation helper maintains a fixed context window, left-pads short prompts, maps tokens back to text and samples from softmax probabilities after temperature scaling. A fresh seed would make comparisons easier. Because this architecture does not supply a key-padding mask, the left-padding tokens can affect the attention output; this is a limitation of the exercise design.

### Transformer encoder blocks

An encoder refines each token while retaining the shape (batch, sequence, embedding). The custom lab implementation uses a pre-normalization arrangement:

```text
Z = X + MHA(LayerNorm(X), LayerNorm(X), LayerNorm(X))
Y = Z + FFN(LayerNorm(Z))
```

The feed-forward network expands each token representation, applies a nonlinear activation, and projects back to D dimensions. This separates inter-token information exchange (attention) from intra-token feature transformation (feed-forward network).

Layer normalization calculates the mean and variance across the feature dimension of each token independently. Per-dimension trainable scale and bias restore representational flexibility after normalization. Residual connections preserve the input contribution and provide a more direct route for gradients, connecting this architecture conceptually to the residual CNNs studied earlier.

The encoder notebook implements fixed sinusoidal positional encoding:

```text
PE(pos, 2i)   = sin(pos / 10000^(2i/D))
PE(pos, 2i+1) = cos(pos / 10000^(2i/D))
```

The precomputed encoding is registered as a buffer rather than a trainable parameter, and sliced to match the sequence length. Registered buffers follow device transfers and are included in the model state by default. This differs from the learned position embeddings used in the attention lab.

### Practical lab — IMDB sentiment classification with transformer encoders

The uploaded `C3M3_Lab_2_encoder.ipynb` defines a controlled educational workflow comparing an explicitly assembled encoder with PyTorch's built-in TransformerEncoder. **The supplied notebook contains no executed code cells or saved results**, so the following describes its implementation and planned comparison, not observed performance.

The lab requests up to 2,000 training reviews and 500 test reviews from IMDB; labels represent positive or negative sentiment. A custom vocabulary is built only from training texts, capped at 5,000 tokens with minimum frequency two. Special IDs distinguish padding (0), unknown words (1), start (2) and end (3). Reviews are truncated/padded to 256 tokens and loaded in batches of 32.

| Setting | Custom encoder | Built-in encoder |
|---|---|---|
| Embedding dimension | 128 | 128 |
| Number of heads | 8 | 8 |
| Encoder layers | 2 | 2 |
| FFN dimension | 512 | 512 |
| Per-head dimension | 16 | 16 |
| Position encoding | Fixed sinusoidal | Fixed sinusoidal |
| Normalization order | Pre-norm | Default post-norm |
| Dropout | 0.1 at embeddings | 0.1 at embeddings and internal encoder sublayers |
| Key-padding mask | Not applied | Applied inside attention |
| Sequence pooling | Unmasked mean | Unmasked mean |
| Class head | Linear 128 → 2 | Linear 128 → 2 |
| Training plan | Adam 0.001, CE, five epochs | Adam 0.001, CE, five epochs |

Token embeddings are multiplied by sqrt(128) before adding positions. The custom model uses ModuleList to register two independently instantiated encoder blocks. The built-in wrapper returns sequence memory and its key-padding mask, allowing reuse for other tasks such as a future encoder-decoder system.

For nominal full batches, token IDs have shape (32, 256), embeddings and encoder output (32, 256, 128), pooled representation (32, 128) and logits (32, 2). The classification loss expects those raw logits and integer class labels. During inference, evaluation mode and no-gradient computation are followed by softmax and selection of the predicted class.

The lab narrative reports an illustrative usual accuracy range of 73–76% across its runs, but this is course-provided commentary, not a verified outcome of the uploaded notebook or of this portfolio. No actual accuracy, loss, convergence time or example sentiment prediction is claimed.

#### Key technical takeaways and suggested improvements

1. **Padding needs consistent treatment.** A key-padding mask prevents valid queries from attending to padding keys, but does not automatically exclude padded query positions from pooling. Both notebook classifiers average all positions, including padding; the custom model also omits attention masking. Mask both the attention and the aggregation, or adopt an appropriate dedicated classification token. Setting padding_idx on an embedding alone does not solve this because positional representations and subsequent transformations can make padded states nonzero.
2. **Compare architectures fairly.** The custom and built-in models differ in normalization placement, dropout and padding-mask handling. They do not form a controlled implementation-only comparison. Match these settings, seeds, initialization policy, training budget and data splits before attributing accuracy differences to architecture.
3. **Use a proper validation split.** The notebook's training helper evaluates the nominal test loader over epochs and the narrative suggests selecting the best epoch. A separate validation split should determine checkpoint selection; consult the held-out test only after choices are fixed. A one- or two-point accuracy difference on 500 samples cannot establish statistical equivalence without further analysis.
4. **Confidence is not calibration.** Softmax probabilities are not automatically reliable estimates of correctness. Evaluate calibration, errors and uncertainty using independent data before using confidence thresholds.
5. **Maintain device consistency.** The illustrative initial evaluation sends inputs to the detected device but does not explicitly move the custom model there first. On CUDA, the standalone cell may fail with a device mismatch. Place models and tensors on the same device before inference.
6. **Tokenization is a modeling decision.** The IMDB tokenizer strips non-ASCII letters and punctuation and lowercases. This simplification is poorly suited to multilingual text or tasks where inflection, apostrophes, accents or punctuation carry meaning. Subword tokenizers and language-specific evaluation are important in broader NLP systems.
7. **Interpretation requires care.** Attention weights help inspect token interactions, but should not be treated as definitive causal explanations of a prediction. As with vision attribution, separate diagnostic visualization from validated evidence.

An illustrative masked pooling operation for a sequence already encoded with correct padding handling:

```python
valid = (~padding_mask).unsqueeze(-1).to(memory.dtype)
pooled = (memory * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
```

These lessons extend the previous DistilBERT request-dispatcher exercise by revealing the architecture beneath a pretrained model. They are also relevant to independently developed text classification, semantic retrieval, multilingual language-assessment and translation pipelines.

### Decoder-only transformers and causal language modeling

A decoder-only network uses masked self-attention, residual connections, normalization and a position-wise feed-forward network. It does not need the encoder-memory cross-attention module found in a sequence-to-sequence decoder. PyTorch's encoder-layer building blocks can therefore be reused with a causal mask to construct a decoder-only network.

During training, a sequence provides next-token targets at every position. The input and target sequences are offset by one token. A causal mask prevents a query at position i from accessing keys at later positions j > i. This makes parallel supervision across positions possible without leaking future target tokens into each query.

```text
Original: The   cat    chased  the  dog
Inputs:   The   cat    chased  the
Targets:  cat   chased the     dog
```

For additive masking, the mask is zero on and below the diagonal and negative infinity above it. Adding it to the scaled dot-product scores before softmax gives future positions zero attention weight. The executed notebook demonstrated this explicitly with a 5 × 5 tensor: the first attention row was [1, 0, 0, 0, 0], and the second was approximately [0.2330, 0.7670, 0, 0, 0].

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

### Practical lab — building a Shakespeare decoder

The executed `C3M3_Lab_3_decoder.ipynb` implements a custom pre-norm decoder block and then builds the training model using a stack of PyTorch TransformerEncoder layers configured with causal masking and key-padding masks. The architecture combines scaled token embeddings, fixed sinusoidal positions, dropout, pre-norm masked attention and FFN blocks, final layer normalization, and vocabulary projection.

A standalone block test retained shape (2, 6, 256). The random input had mean -0.0255 and standard deviation 0.9903; the output had mean -0.0363 and standard deviation 1.0503. This illustrates one well-behaved forward pass but does not establish stable optimization at arbitrary depth. A separate complete decoder test transformed token IDs of shape (2, 8) into vocabulary logits of shape (2, 8, 100).

#### Recorded dataset and training configuration

| Setting | Recorded value |
|---|---:|
| Corpus | Tiny Shakespeare, 1,115,394 characters |
| Vocabulary size | 6,000 |
| Unique corpus tokens | 14,298 |
| Reported unknown-token rate | 3.4% |
| Context length | 25 tokens |
| Total shifted sequences | 293,574 |
| Training / validation sequences | 264,216 / 29,358 |
| Batch size | 32 |
| Training / validation batches | 8,257 / 918 |
| Embedding dimension | 256 |
| Attention heads | 8 (32 dimensions per head) |
| Encoder layers reused as causal blocks | 4 |
| FFN dimension | 1,024 |
| Positional encoding capacity | 5,000 positions |
| Dropout | 0.1 |
| Model parameters | 6,237,552 |
| Optimizer / learning rate | Adam / 0.0001 |
| Loss | Cross-entropy, padding targets ignored |
| Device | CUDA |

The helper printed vocabulary coverage of 110.2%, an impossible value for an ordinary fraction of token occurrences. The calculation is not available in the notebook and should be audited rather than treated as valid coverage. The reported unknown rate is retained as a logged value, not independently verified.

| Epoch | Recorded average training loss |
|---:|---:|
| 1 | 4.4761 |
| 2 | 3.8728 |
| 3 | 3.6251 |
| 4 | 3.4415 |
| 5 | 3.2798 |

Training loss fell approximately 26.7% across the five epochs. Although the helper created a validation loader, the training call does not pass it; no validation loss or held-out perplexity is recorded. The model learned from a larger number of next-token predictions per window than the previous single-target attention model, but the experiments differ in vocabulary, architecture, batch size, learning rate and supervision, so their loss values cannot establish a controlled performance ranking.

The final generation used the prompt “To be or not,” followed by autoregressive sampling at temperature 0.3 with a configured maximum length of 100. The saved output resembles theatrical dialogue, with short questions, speaker labels and punctuation, but it contains awkward and inconsistent phrases. This is qualitative evidence of learned corpus structure, not proof of coherent language understanding or accurate quotation.

#### Key technical takeaways

- **Causal structure matters at training time.** Without a future mask, a position can read tokens it is meant to predict, producing misleadingly low loss. Test that changing later tokens leaves earlier logits unaffected in evaluation mode.
- **Padding and causality are different constraints.** A causal mask blocks future positions; a key-padding mask excludes padding tokens; the loss ignores padding targets. Audit the mask types and fully blocked rows, especially when left-padding prompts, to prevent numerical problems.
- **Parallel training does not mean parallel autoregressive generation.** The model trains across sequence positions simultaneously, but standard generation must feed selected tokens back sequentially. KV caching is a later inference optimization, not used or benchmarked in this notebook.
- **Context capacity is not training coverage.** The sinusoidal table supports 5,000 positions, but the model was trained on sequences of length 25. This does not demonstrate reliable long-context behavior. Naive attention memory grows quadratically with sequence length.
- **Split text before windowing.** A validation dataset created from overlapping windows may share near-identical context with training data if split randomly after window construction. The helper's splitting logic is not verified here. A contiguous or document-level held-out split and train-only vocabulary provide stronger evaluation.
- **Compare generation with appropriate metrics.** Use held-out cross-entropy/perplexity and diverse qualitative prompts, with a controlled decoding configuration. Temperature changes the probability distribution used in sampling; it cannot repair insufficient model knowledge.
- **Architectural reuse is powerful.** The same basic encoder-layer machinery becomes a decoder-only language model when paired with causal masks and shifted next-token targets. The training objective, masking and output head are as important as the layer definitions.

### Encoder-decoder transformers — sequence-to-sequence learning

An encoder-decoder Transformer combines bidirectional analysis of the source sequence with causal generation of a separate target sequence. Unlike the decoder-only language model above, the target-side decoder has a dedicated cross-attention sublayer.

| Attention operation | Queries | Keys and values | Visibility |
|---|---|---|---|
| Encoder self-attention | Source states | Source states | All non-padding source positions |
| Decoder masked self-attention | Target states | Target states | Current and earlier non-padding target positions |
| Decoder cross-attention | Contextual target states | Encoder memory | All non-padding source positions |

For source length S and target length T, the cross-attention score matrix has shape T × S per sample and head. It need not be square. The attention weights are obtained from the scaled query-key dot product followed by softmax; multiplying by the values produces the contextual update. Residual connections, normalization and position-wise feed-forward layers refine the representations. A decoder layer for an encoder-decoder model has two attention sublayers; an encoder layer has one.

```text
English tokens → embedding + position signal → encoder → source memory
                                                            ↓
German prefix → embedding + position signal → causal self-attention
                                                            ↓
                                                     cross-attention
                                                            ↓
                                                feed-forward + output head
                                                            ↓
                                                German vocabulary logits
```

Source padding masks prevent attention to padded source keys, and target padding masks exclude padded target keys. The causal target mask prevents future-token leakage. Cross-attention does not need a causal source mask: the source is known before translation starts. Its padding mask must still be passed through.

Training uses teacher forcing: given a target sequence beginning with a start marker, input tokens and target labels are shifted by one. Cross-entropy is calculated from raw vocabulary logits, ignoring padding indices. During inference, an initial start token is repeatedly extended by a predicted token until the end marker or a length limit. A decoder-only model can also perform translation via prompting, but encoder-decoder models provide an explicit, reusable source representation.

#### Practical assignment — English–German translation system

**Source:** executed C3M3_Assignment notebook. Three graded components were completed with AI assistance, and all three local unit tests passed.

The lab is a configurable bilingual translation framework rather than a single multilingual model. German was selected as the target language.

| Data and training setting | Recorded value |
|---|---:|
| Available English–German pairs | 320,340 |
| Pairs prepared (first capped subset) | 150,000 |
| Training / validation pairs | 135,000 / 15,000 |
| English vocabulary | 7,727 |
| German vocabulary | 11,976 |
| Minimum token frequency | 2 |
| Maximum padded sequence length | 40 |
| Batch size | 64 |
| Training / validation batches | 2,110 / 235 |
| Random seed | 42 |
| Embedding/model dimension | 256 |
| Attention heads | 8 (32 dimensions per head) |
| Encoder / decoder depth | 3 / 3 |
| Feed-forward dimension | 512 |
| Dropout | 0.1 |
| Optimizer / initial LR | Adam / 0.001 |
| Objective | CrossEntropyLoss(ignore_index=0) |
| Configured training epochs | 2 |
| Execution device | CUDA |

The separate vocabularies use padding, unknown, start and end tokens, with padding at index zero. Token indices are embedded and combined with sinusoidal positional information. The fixed positional encoding is a registered buffer, not a trainable parameter. The decoder additionally scales target embeddings by the square root of the model dimension, as specified by the exercise hints.

The architecture uses native PyTorch TransformerEncoderLayer, TransformerEncoder, TransformerDecoderLayer and TransformerDecoder components. Its wrapper routes encoder memory and source padding metadata into the decoder. Output projection maps each 256-dimensional decoder state to a vector of German vocabulary logits. The logits are not themselves probabilities.

| Architecture verification | 5,000-token illustrative vocabularies | Actual German run |
|---|---:|---:|
| Encoder | 2,861,312 | 3,559,424 |
| Decoder | 4,937,352 | 8,516,040 |
| **Total trainable parameters** | **7,798,664** | **12,075,464** |

The real vocabulary sizes increase parameter count by approximately 54.84% relative to the illustrative model. The decoder accounts for approximately 70.52% of the actual parameters, due to cross-attention, larger target vocabulary and the output projection. These counts match the logged architecture summaries.

| Forward-pass tensor | Recorded shape |
|---|---|
| Source token indices | [64, 40] |
| Target prefix indices | [64, 39] |
| Encoder memory (derived) | [64, 40, 256] |
| Output logits | [64, 39, 11976] |

The notebook confirms that the last output dimension matches the German vocabulary. The example expected output of 11,603 corresponds to a different vocabulary, not a defect. The actual forward pass produces 29,892,096 logits (approximately 114 MiB at FP32 before considering other allocations).

| Graded exercise | Local test |
|---|---|
| Encoder | All tests passed |
| Decoder | All tests passed |
| EncoderDecoder | All tests passed |

The first recorded epoch yielded training loss **2.412** and validation loss **1.589**. No second-epoch output, generated translations, independent translation quality metric or final numeric grader score is available in this notebook snapshot. The later course dashboard indicates six of eight graded assessments completed; this is separate evidence from the local unit tests.

#### Key technical takeaways and limitations

- Attention is a configurable information-routing operation. Changing the source of Q, K and V and the visibility mask changes the architecture's behavior.
- Model shape and parameter-count tests are useful integration checks but do not establish translation quality. Test causal invariance, mask propagation, handling of empty/padded inputs and end-token generation independently.
- Vocabulary construction preceded the random 90/10 split in this exercise. A stronger evaluation protocol splits first, builds vocabulary on training text only, and keeps any duplicates or near-duplicates together to limit leakage. The capped subset is not necessarily representative of the full corpus.
- Compare translation quality using held-out examples, suitable automatic metrics such as BLEU or chrF, and human evaluation of meaning and fluency. Training loss alone is insufficient.
- Modern production systems may use subword tokenization, beam search, cached decoding and more robust training and evaluation. These were not benchmarked here.
- The model is built by composing PyTorch blocks; it is not an independently implemented low-level Transformer or a pretrained multilingual translation system.

---

Course-based learning record. See the [source and reproducibility notes](README.md#attribution-and-reproducibility) for scope and limitations.
