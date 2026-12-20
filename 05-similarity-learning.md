# Similarity learning and image retrieval

I studied learning objectives that organize an embedding space rather than predict a class directly, and worked with practical retrieval and verification examples.

[Documentation index](README.md) · [Portfolio overview](../README.md)

## Module 1 — Designing custom architectures

A standard sequential model applies the same modules in a fixed order. More sophisticated architectures can reuse a layer, combine tensors from different paths, or choose a route based on input.

PyTorch's dynamic computation graph records the operations actually performed during the forward pass. Gradients propagate through the executed branches. A custom forward method makes this flexibility explicit.

Submodules should be registered in the constructor: use attributes, Sequential, ModuleList or ModuleDict. Modules in a plain Python list are not automatically registered with their enclosing Module. This can prevent their parameters from being included in optimizers, state dictionaries and device transfers. Repeating a list containing a single module duplicates references, not independent layers.

### Siamese networks and metric learning

A Siamese network uses the same encoder to process multiple related inputs. Sharing parameters ensures that inputs are mapped into one consistent embedding space. Gradients from the different branches contribute updates to the same parameters.

Rather than directly predicting a category, the encoder can generate a feature vector for distance-based comparison.

- Contrastive learning uses positive and negative pairs.
- Triplet learning uses an anchor, a positive and a negative.
- Euclidean distance measures absolute separation; cosine similarity measures directional similarity.
- Loss design determines which comparisons are encouraged or penalized.

For triplet loss with margin m, the common objective is:

```text
L = max(0, d(anchor, positive) − d(anchor, negative) + m)
```

For example, an anchor-positive distance of 0.4, anchor-negative distance of 0.6 and margin 0.5 yield a triplet loss of max(0, 0.4 − 0.6 + 0.5) = 0.3. Increasing the negative distance to 1.0 makes the loss zero. The model learns relative ordering rather than just whether an individual image belongs to a class.

A positive example should ideally be a distinct item with the desired matching relation. Negative examples should reflect meaningful differences rather than trivial shortcuts. Hard-negative selection can provide stronger supervision, but noisy negatives can harm learning.

#### Signature verification experiment

The signature dataset included 51 identities, 979 genuine and 929 forged samples. The recorded experiment used 4,080 training triplets, 1,020 validation triplets, a 128-dimensional embedding, AdamW at 0.001, a step scheduler, triplet margin 1 and verification threshold 0.8.

Across five epochs, validation loss remained 1.0 and accuracy stayed at 50%. One forged example was incorrectly classified as genuine at a displayed embedding distance of 0.0000. These observations strongly suggest a degenerate embedding representation or related training failure. They do not prove the specific cause. Useful follow-up work would inspect embedding variance, distance distributions, label correctness, gradient magnitudes and preprocessing.

This is an important failure to preserve: a model can execute without error, yet learn little useful structure.

#### Satellite image change detection

A second similarity-learning experiment used pretrained EfficientNet features projected into 128 dimensions, with 780 training and 196 validation pairs. It used weighted contrastive loss, margin 2, AdamW and a plateau scheduler.

The task combined increase and decrease labels into a binary change/no-change problem; a color-based HSV heuristic attempted to infer direction separately.

- Best training-stage validation loss: 0.5476 at epoch eight.
- Recorded evaluation loss: 0.5380.
- Validation-calibrated threshold: 0.8573.
- Accuracy: 83.67%.
- Macro F1: 0.8222.
- Evaluation support: 68 no-change and 128 change examples.

A single unseen positive pair was correctly detected with distance 1.0864. This is a demonstration rather than an independent benchmark. Threshold tuning and evaluation on the same validation split may produce optimistic results. The HSV heuristic can be sensitive to natural color, illumination and seasonal changes and is not a robust general semantic change detector.

#### Practical project: fashion classification and visual search

The curated fashion dataset covered dress, hat, longsleeve, pants, shoes, shorts and t-shirt categories. Training used resized 64 × 64 images with horizontal flips and rotation, while validation used deterministic resizing and normalization.

The classifier used weighted cross-entropy, Adam at 0.01 and step scheduling.

| Epoch | Train loss | Train accuracy | Validation loss | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 1.7581 | 29.24% | 1.6822 | 32.01% |
| 2 | 1.5273 | 41.74% | 1.6737 | 37.53% |
| 3 | 1.3962 | 48.12% | 1.8352 | 33.91% |
| 4 | 1.3452 | 50.53% | 1.5980 | 40.68% |
| 5 | 1.2345 | 54.31% | 1.4549 | 41.84% |

The final epoch returned the best recorded validation accuracy. This is modest performance, consistent with the exercise's emphasis on constructing a small model rather than extensive training. The gap between training and validation suggests limited generalization; the underlying causes were not isolated.

For visual search, the classifier's backbone was copied into a Siamese-style encoder that mapped images into 64-dimensional embeddings. A dynamic triplet dataset retrieved an anchor, a random same-category sample and a random different-category sample. The positive sampling approach could choose the same original item as the anchor.

The triplet training loss decreased from 0.7271 to 0.5743 across five epochs. The retrieval demo used a catalog of 276 items. In one t-shirt query, the closest result was a t-shirt and the next four were dresses. Category-based precision@1 was 1 and precision@5 was 0.2 for that individual query. No dataset-wide retrieval score was recorded. Same-category matching is a limited proxy for style, material or visual equivalence.

The graded assignment achieved 28/30: inverted block 10/10, backbone 10/10, triplet dataset 8/10. The last exercise reported an unpacking error in a grader test, even though the subsequently inspected implementation matched the instructions and a synthetic check of 600 sampled triplets verified expected label relations. A stale submission or a grader-specific input condition is possible but unconfirmed. The full-score correction was not verified.

---

Course-based learning record. See the [source and reproducibility notes](README.md#attribution-and-reproducibility) for scope and limitations.
