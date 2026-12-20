# Computer vision and custom CNN architectures

My focus here was on understanding how convolutional architectures are built, how their representations change with depth and how pretrained weights can be adapted.

[Documentation index](README.md) · [Portfolio overview](../README.md)

## Module 4 — CNNs and debugging

A convolutional neural network preserves spatial structure and learns local patterns. A convolution applies shared filters across the image, unlike a fully connected layer with unique weights for every input position.

CNN building blocks:

- Convolution: kernel size, channel count, stride, padding and learned filters.
- Nonlinearity: allows features to combine into more complex representations.
- Pooling: reduces spatial resolution and computation.
- Flattening or global average pooling: connects convolutional representations to a classifier.
- Dropout and augmentation: help reduce overfitting.
- Batch normalization: normalizes intermediate features using training statistics and learned affine parameters.

The nature-classifier lab recorded a best validation accuracy of approximately 80% at epoch 13, with final accuracy of 79.56% and loss 0.6369 after 15 epochs. A later assignment used custom CNNs for AI-generated versus real image classification. The available record supports the architectural and debugging work, but I have not reconstructed a verified final score for that assignment here.

Debugging principles:

1. Inspect input/label shapes, device and dtype.
2. Check the sample and class distributions.
3. Run a small batch through the model before extensive training.
4. Verify that loss is finite and gradients reach trainable parameters.
5. Attempt to overfit a tiny subset to detect implementation errors.
6. Compare train and validation curves; inspect misclassified examples rather than relying solely on headline scores.

## Module 2 — TorchVision and transfer learning

TorchVision brings together pretrained vision models, image transforms, standard datasets and utilities for classification, detection and segmentation.

Image preprocessing typically includes resizing, tensor conversion and normalization. Training may add randomized flips, crops, rotations or color changes when they preserve the relevant labels.

Classification returns image-level labels; object detection additionally estimates bounding boxes; segmentation predicts spatial masks at pixel level. Each task has distinct supervision and evaluation requirements.

### Transfer learning strategies

| Strategy | Trainable parameters | Trade-off |
|---|---|---|
| Feature extraction | New classifier head | Fast, fewer parameters, limited feature adaptation |
| Partial fine-tuning | Head and selected backbone layers | Balance between adaptation and computation |
| Full fine-tuning | Entire network | Greater flexibility and potential cost or overfitting |

Freezing a parameter with `requires_grad=False` stops gradient-based updates to it. This does not automatically make batch-normalization buffers immutable; the mode of frozen modules also matters when strict feature extraction is required.

In a MobileNetV3 Small digit experiment, feature extraction reached 82.60%, partial fine-tuning 84.00%, and full fine-tuning 78.14%. These runs were sequential and do not provide a controlled causal comparison of strategies.

The second FakeFinder assignment used a MobileNetV3 Large pretrained backbone with a balanced dataset of 5,000 training and 1,000 validation examples. Its recorded one-epoch evaluation produced 85.3% accuracy, 85.36% precision, 85.3% recall and 0.3356 loss. All five local exercise tests passed. This suggests the value of pretrained representations for this exercise, but is not evidence that synthetic-image detection generalizes to arbitrary image generators.

### ResNet — residual learning

Deep networks can be difficult to optimize because gradients pass through many transformations. Residual blocks introduce an identity or projection path.

```text
x ─── F(x) ───┐
└───────────── + ── output
```

In its simplest form:

```text
y = F(x) + x
dy/dx = dF(x)/dx + I
```

The additive identity term provides a more direct route for backward gradients. It does not guarantee that gradients never vanish. If the main path changes the channel count or spatial resolution, the shortcut needs an appropriate projection so the shapes can be added. In common implementations, a 1 × 1 convolution with the corresponding stride handles this alignment.

Residual learning allows a block to refine an existing representation rather than reconstruct all the information at each stage. The course introduced custom residual blocks and depth scaling. A verified numerical result from the specific ResNet architecture lab was not available at this checkpoint.

### DenseNet — feature reuse through concatenation

DenseNet extends feature reuse by concatenating earlier and newly learned features rather than adding them. Within a dense block, each layer receives all preceding feature channels.

```text
x₀ → H₁ → x₁
[x₀, x₁] → H₂ → x₂
[x₀, x₁, x₂] → H₃ → x₃
```

With initial channels C₀, growth rate k and L layers, the block output has C₀ + Lk channels.

For the lecture example with four initial channels and growth rate two, the first two layers produce six and eight concatenated channels respectively. Six such layers produce 16 channels; a transition with compression factor 0.5 reduces these to eight before pooling. This gives a concrete view of how feature reuse increases channel count and why transition layers matter for memory and computation.

A typical dense layer contains a 1 × 1 bottleneck followed by a 3 × 3 convolution that produces k new channels. The bottleneck controls the intermediate width, making feature extraction more economical as the concatenated input grows. Transition layers reduce channels through a 1 × 1 convolution and halve spatial resolution with average pooling.

| ResNet | DenseNet |
|---|---|
| Element-wise addition | Channel-wise concatenation |
| Typically fixed block-output width | Width grows inside each dense block |
| Identity or projected shortcut | Reuses earlier dense-layer features |
| Residual learning | Dense connectivity and feature reuse |

DenseNet can improve feature reuse and gradient access, but retaining and concatenating intermediate features also creates memory costs.

#### Land-use image classification

The DenseNet lab used UC Merced imagery: 2,100 images across 21 classes, split 1,680/420 for training/validation. Images were resized to 224 × 224, batch size 32, Adam learning rate 0.001, mixed FP16 and seed 42.

The custom architecture followed a DenseNet-121-style configuration with block depths (6, 12, 24, 16), growth rate 32, initial width 64, bottleneck multiplier 4 and compression factor 0.5.

| Model | Training epochs | Recorded validation accuracy | Recorded validation loss |
|---|---:|---:|---:|
| Custom DenseNet | 20 | 76.90% | 0.8011 |
| Pretrained DenseNet-121, classifier adaptation | 5 | 86.90% | 0.5269 |

The pretrained model improved validation accuracy by ten percentage points in this recorded comparison. Fewer epochs does not establish a lower wall-clock runtime. Individual classes behaved differently: freeway accuracy rose from 40% to 85%, and agricultural imagery from 55% to 95%, while buildings fell from 80% to 60%.

### MobileNet — efficient inverted residual blocks

Mobile architectures reduce computational cost by separating spatial convolutions from channel transformations.

A standard convolution with kernel size K, input channels C and output channels D uses roughly K²CD weights (excluding bias). A depthwise spatial convolution followed by a pointwise convolution uses K²C + CD weights under a depth multiplier of one. This can substantially reduce arithmetic and parameter count, although actual hardware speed depends on implementation.

The assignment implemented a simplified MobileNetV2-inspired block:

```text
Input → 1×1 expansion → 3×3 depthwise convolution → 1×1 projection
  └──────────── identity or projection shortcut ────────────────┘
                                addition → ReLU
```

The architecture is narrow → wide → narrow, expanding hidden channels before spatial filtering. A depthwise convolution sets the number of groups to the number of input channels. Projection back to a narrower width is linear apart from batch normalization.

This assignment's implementation differs from original MobileNetV2: it uses a projection shortcut when shapes differ and applies a final ReLU after addition.

For an input with 16 channels, expansion factor 3 and stride 1, the block expanded to 48 channels, depthwise-filtered them, and projected back to 16. The recorded parameter count was 2,192, matching the expected model summary.

The complete backbone was assembled from a stem and three inverted residual blocks:

| Stage | Output shape (excluding batch) |
|---|---|
| Input | 3 × 64 × 64 |
| Stem | 16 × 32 × 32 |
| Block 1 | 24 × 16 × 16 |
| Block 2 | 32 × 8 × 8 |
| Block 3 | 64 × 4 × 4 |

The backbone had 32,584 trainable parameters. Global adaptive average pooling converts its final spatial representation to a 64-dimensional vector, which can be used by a classification head or an embedding-based retrieval system.

---

Course-based learning record. See the [source and reproducibility notes](README.md#attribution-and-reproducibility) for scope and limitations.
