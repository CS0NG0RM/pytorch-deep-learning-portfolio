# Computer vision and custom CNN architectures

My focus here was on understanding how convolutional architectures are built, how their representations change with depth and how pretrained weights can be adapted.

[Back to portfolio overview](README.md)

## CNNs and debugging

A convolutional neural network preserves spatial structure and learns local patterns. A convolution applies shared filters across the image, unlike a fully connected layer with unique weights for every input position.

CNN building blocks:

- Convolution: kernel size, channel count, stride, padding and learned filters.
- Nonlinearity: allows features to combine into more complex representations.
- Pooling: reduces spatial resolution and computation.
- Flattening or global average pooling: connects convolutional representations to a classifier.
- Dropout and augmentation: help reduce overfitting.
- Batch normalization: normalizes intermediate features using training statistics and learned affine parameters.

I used a small CNN for nature-image classification, then explored image authenticity classification. The main focus was on understanding convolutional architectures and debugging their training behavior.

Debugging principles:

1. Inspect input/label shapes, device and dtype.
2. Check the sample and class distributions.
3. Run a small batch through the model before extensive training.
4. Verify that loss is finite and gradients reach trainable parameters.
5. Attempt to overfit a tiny subset to detect implementation errors.
6. Compare train and validation curves; inspect misclassified examples rather than relying solely on headline scores.

## TorchVision and transfer learning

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

I compared feature extraction, partial fine-tuning and full fine-tuning. The amount of training data and the similarity to the pretraining domain influence which strategy is most appropriate.

An adapted MobileNetV3 achieved around 85% validation accuracy on a curated real-versus-generated image dataset. That is not evidence that the classifier generalizes to arbitrary image generators.

For feature extraction, I can replace the final classifier without updating the pretrained backbone. The example uses ResNet-18, as in the chest X-ray and street-classification work.

```python
import torch
from torchvision.models import resnet18, ResNet18_Weights
from torch import nn

model = resnet18(weights=ResNet18_Weights.DEFAULT)
for parameter in model.parameters():
    parameter.requires_grad_(False)

model.fc = nn.Linear(model.fc.in_features, 3)
model.eval()
model.fc.train()
```

This keeps the backbone in evaluation mode and leaves the new head trainable. If a training loop calls `model.train()`, the frozen backbone's mode must be restored to prevent updates to batch-normalization statistics.

### ResNet - residual learning

Deep networks can be difficult to optimize because gradients pass through many transformations. Residual blocks introduce an identity or projection path.

A residual block passes the input through a learned transformation and adds the original input back to the result.

In its simplest form:

$$
y=F(x)+x,\qquad \frac{\partial y}{\partial x}=\frac{\partial F(x)}{\partial x}+I.
$$

The additive identity term provides a more direct route for backward gradients. It does not guarantee that gradients never vanish. If the main path changes the channel count or spatial resolution, the shortcut needs an appropriate projection so the shapes can be added. In common implementations, a 1 x 1 convolution with the corresponding stride handles this alignment.

Residual learning allows a block to refine an existing representation rather than reconstruct all the information at each stage. The course introduced custom residual blocks and depth scaling.

A minimal residual block makes the shortcut explicit. In this example the spatial dimensions and channel count remain unchanged.

```python
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.activation = nn.ReLU()

    def forward(self, x):
        return self.activation(x + self.main(x))
```

The addition is the key difference from a plain stack of convolutional layers. A projection would be needed if the shapes differed.

### DenseNet - feature reuse through concatenation

DenseNet extends feature reuse by concatenating earlier and newly learned features rather than adding them. Within a dense block, each layer receives all preceding feature channels.

$$
x_l=H_l([x_0,x_1,\ldots,x_{l-1}]).
$$

With initial channels $C_0$, growth rate k and L layers, the block output has $C_0$ + Lk channels.

For the lecture example with four initial channels and growth rate two, the first two layers produce six and eight concatenated channels respectively. Six such layers produce 16 channels; a transition with compression factor 0.5 reduces these to eight before pooling. This gives a concrete view of how feature reuse increases channel count and why transition layers matter for memory and computation.

A typical dense layer contains a 1 x 1 bottleneck followed by a 3 x 3 convolution that produces k new channels. The bottleneck controls the intermediate width, making feature extraction more economical as the concatenated input grows. Transition layers reduce channels through a 1 x 1 convolution and halve spatial resolution with average pooling.

| ResNet | DenseNet |
|---|---|
| Element-wise addition | Channel-wise concatenation |
| Typically fixed block-output width | Width grows inside each dense block |
| Identity or projected shortcut | Reuses earlier dense-layer features |
| Residual learning | Dense connectivity and feature reuse |

DenseNet can improve feature reuse and gradient access, but retaining and concatenating intermediate features also creates memory costs.

A simplified dense layer instead concatenates its new features with the original input:

```python
class DenseLayer(nn.Module):
    def __init__(self, channels, growth):
        super().__init__()
        self.features = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, growth, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return torch.cat((x, self.features(x)), dim=1)
```

This illustrates the growth-rate concept without reproducing the full coursework DenseNet. The next layer has to accept the increased channel count.

#### Land-use image classification

I compared a custom DenseNet with an adapted pretrained DenseNet-121 on aerial land-use images. The pretrained network performed better in this exercise despite a shorter training run. The useful lesson was that pretrained features can reduce how much data and computation a new classifier needs, although the two runs were not a controlled comparison.

### MobileNet - efficient inverted residual blocks

Mobile architectures reduce computational cost by separating spatial convolutions from channel transformations.

A standard convolution with kernel size K, input channels C and output channels D uses roughly K²CD weights (excluding bias). A depthwise spatial convolution followed by a pointwise convolution uses K²C + CD weights under a depth multiplier of one. This can substantially reduce arithmetic and parameter count, although actual hardware speed depends on implementation.

The assignment implemented a simplified MobileNetV2-inspired block:

The main path expands channels with a 1 x 1 convolution, applies spatial depthwise convolution and projects to the output width. A compatible shortcut is added to the main path, followed by ReLU in the exercise implementation.

The architecture is narrow -> wide -> narrow, expanding hidden channels before spatial filtering. A depthwise convolution sets the number of groups to the number of input channels. Projection back to a narrower width is linear apart from batch normalization.

This assignment's implementation differs from original MobileNetV2: it uses a projection shortcut when shapes differ and applies a final ReLU after addition.

For an input with 16 channels, expansion factor 3 and stride 1, the block expanded to 48 channels, depthwise-filtered them, and projected back to 16. The recorded parameter count was 2,192, matching the expected model summary.

The complete backbone was assembled from a stem and three inverted residual blocks:

| Stage | Output shape (excluding batch) |
|---|---|
| Input | 3 x 64 x 64 |
| Stem | 16 x 32 x 32 |
| Block 1 | 24 x 16 x 16 |
| Block 2 | 32 x 8 x 8 |
| Block 3 | 64 x 4 x 4 |

The backbone had 32,584 trainable parameters. Global adaptive average pooling converts its final spatial representation to a 64-dimensional vector, which can be used by a classification head or an embedding-based retrieval system.
The core of a depthwise-separable convolution can be expressed using grouped convolution:

```python
spatial = nn.Conv2d(48, 48, 3, padding=1, groups=48, bias=False)
pointwise = nn.Conv2d(48, 16, 1, bias=False)
features = pointwise(spatial(expanded_features))
```

Each of the 48 channels is spatially filtered independently before the pointwise layer mixes them. This is the central operation in the inverted residual architecture I studied, not the complete block.


---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
