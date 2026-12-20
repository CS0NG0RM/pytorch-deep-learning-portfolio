# Similarity learning and image retrieval

I studied learning objectives that organize an embedding space rather than predict a class directly, and worked with practical retrieval and verification examples.

[Back to portfolio overview](README.md)

## Designing custom architectures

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

$$
L=\max(0,d(a,p)-d(a,n)+m).
$$

For example, an anchor-positive distance of 0.4, anchor-negative distance of 0.6 and margin 0.5 yield a triplet loss of max(0, 0.4 - 0.6 + 0.5) = 0.3. Increasing the negative distance to 1.0 makes the loss zero. The model learns relative ordering rather than just whether an individual image belongs to a class.

A positive example should ideally be a distinct item with the desired matching relation. Negative examples should reflect meaningful differences rather than trivial shortcuts. Hard-negative selection can provide stronger supervision, but noisy negatives can harm learning.

### Shared embeddings and triplet supervision

The important implementation detail in the Siamese exercises was using one encoder for all comparisons, rather than independent networks.

```python
from torch import nn
import torch.nn.functional as F

def embed(images):
    vectors = backbone(images).flatten(1)
    return F.normalize(vectors, p=2, dim=1)

loss_fn = nn.TripletMarginLoss(margin=0.5, p=2)
loss = loss_fn(embed(anchor), embed(positive), embed(negative))
```

Here the backbone returns a pooled feature vector per image. The normalized embeddings are used for this illustrative triplet objective; all three branches update the same backbone.

#### Signature verification experiment

The signature dataset included 51 identities, 979 genuine and 929 forged samples. The recorded experiment used 4,080 training triplets, 1,020 validation triplets, a 128-dimensional embedding, AdamW at 0.001, a step scheduler, triplet margin 1 and verification threshold 0.8.

The experiment used triplet supervision to investigate signature verification. I would assess such a system using separation between genuine and forged embedding distances, threshold calibration on validation data and verification metrics on an independent test set.

The key distinction is between a functioning training loop and embeddings that actually separate matching from nonmatching examples.

#### Satellite image change detection

I worked with paired satellite images to detect changes using shared feature extraction and distance-based comparison. The model achieved roughly 84% accuracy in validation. Threshold selection and evaluation used the same validation split, so an independent test set would be needed to assess generalization. Seasonal changes, illumination and camera differences can be confused with semantic changes.

#### Practical project: fashion classification and visual search

The curated fashion dataset covered dress, hat, longsleeve, pants, shoes, shorts and t-shirt categories. Training used resized 64 x 64 images with horizontal flips and rotation, while validation used deterministic resizing and normalization.

The classifier used weighted cross-entropy, Adam at 0.01 and step scheduling.

The classification head demonstrates how to adapt a compact backbone for a multi-class task. The exercise focused on constructing the architecture rather than exhaustive performance tuning.

For visual search, the classifier's backbone was copied into a Siamese-style encoder that mapped images into 64-dimensional embeddings. A dynamic triplet dataset retrieved an anchor, a random same-category sample and a random different-category sample. The positive sampling approach could choose the same original item as the anchor.

The retrieval demonstration used a catalog of 276 items. Same-category matching is a limited proxy for style, material or visual equivalence; a meaningful retrieval evaluation would use independent queries and aggregate metrics such as Recall@K or mean average precision.

A synthetic check of 600 sampled triplets verified the expected label relationships. This checks the sampling contract, not retrieval quality on unseen images.
Once embeddings have been computed, visual search can rank the catalog by similarity instead of training another classifier:

```python
import torch

def retrieve(query, gallery, k=5):
    query = F.normalize(query.reshape(1, -1), dim=1)
    gallery = F.normalize(gallery, dim=1)
    scores = (gallery @ query.T).squeeze(1)
    return torch.topk(scores, k=min(k, len(gallery))).indices
```

For unit-length vectors, the dot product equals cosine similarity. The query image should not also appear in the searchable gallery when evaluating retrieval.


---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
