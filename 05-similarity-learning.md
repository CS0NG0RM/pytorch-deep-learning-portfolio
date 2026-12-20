# Similarity learning and image retrieval

[Back to portfolio overview](README.md)

## Learning a distance rather than a class

In the Siamese network exercises, I used a shared encoder to represent two or three images in the same embedding space. The important implementation detail was to reuse one Module, so gradients from each branch update the same parameters.

Triplet loss encourages the anchor to be closer to its positive example than to its negative by at least a margin $m$:

$$
L=\max(0,d(a,p)-d(a,n)+m).
$$

For distances of 0.4 and 0.6 with a margin of 0.5, the loss is 0.3. If the negative distance increases to 1.0, the loss is zero.

A compact example of triplet supervision using a shared backbone:

```python
from torch import nn
import torch.nn.functional as F

def embed(images):
    return F.normalize(backbone(images).flatten(1), dim=1)

loss_fn = nn.TripletMarginLoss(margin=0.5, p=2)
loss = loss_fn(embed(anchor), embed(positive), embed(negative))
```

## Signature verification

I trained a triplet-loss encoder on signatures from 51 signers, using 128-dimensional embeddings, a margin of 1 and AdamW. The anchor and positive were genuine signatures from the same signer, while the negative was a forgery of that signer's signature. This exercise illustrated how to formulate identity verification as a distance-learning task rather than a fixed set of identity classes.

## Satellite image change detection

I used pretrained EfficientNet features projected into 128 dimensions to detect changes between satellite images. The coursework contained 780 training and 196 validation pairs. A weighted contrastive loss trained the shared encoder, and a distance threshold separated change from no change.

| Validation metric | Result |
|---|---:|
| Accuracy | 83.7% |
| Macro F1 | 0.82 |
| Change-class precision | 0.89 |
| Change-class recall | 0.86 |
| Change-class F1 | 0.87 |
| No-change F1 | 0.77 |

The validation set contained 128 change and 68 no-change examples, so always predicting change would yield 65.3% accuracy, compared with the model’s 83.7%. I selected the distance threshold on that set (approximately 0.86), so these figures describe validation performance.

## Fashion search

I reused the compact backbone from [the CNN chapter](03-computer-vision.md) to create 64-dimensional image embeddings. The training task used seven clothing categories, with 64 x 64 images, weighted cross-entropy and then triplet supervision.

The retrieval demonstration searched a catalog of 276 items. For one t-shirt query, the closest result was another t-shirt, but the next four were dresses. This gave a category-based precision@5 of 1/5 for that query.

The sampling routine could select the same item as both anchor and positive. To avoid that issue, the positive candidate list needs to exclude the anchor index. A class with fewer than two items cannot provide a distinct positive example.

A compact illustration of ranking a gallery using cosine similarity:

```python
import torch

def retrieve(query, gallery, k=5):
    query = F.normalize(query.reshape(1, -1), dim=1)
    gallery = F.normalize(gallery, dim=1)
    scores = (gallery @ query.T).squeeze(1)
    return torch.topk(scores, k=min(k, len(gallery))).indices
```

For retrieval evaluation, the query itself must be excluded from the gallery so that it cannot trivially match itself.

---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
