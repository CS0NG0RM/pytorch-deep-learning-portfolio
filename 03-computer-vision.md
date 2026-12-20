# Computer vision and custom CNN architectures

[Back to portfolio overview](README.md)

## CNNs and transfer learning

I started with a CNN for classifying nature images. The model learned spatial features using convolutions and pooling before the classification layers. In the 15-epoch coursework run with Adam (learning rate 0.001), validation accuracy reached 80% at epoch 13.

One advantage of convolution is weight sharing: the same filter can detect a feature at different positions in an image. Batch normalization uses per-batch statistics during training and running estimates during evaluation. This distinction also matters when adapting pretrained CNNs.

### Adapting MobileNetV3

In the transfer-learning lab, I used an ImageNet-pretrained MobileNetV3 Small for EMNIST digit classification. I first froze the feature extractor and replaced the final classifier layer with a ten-class output.

Selected setup from the lab:

```python
from torch import nn, optim
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)

for param in model.features.parameters():
    param.requires_grad = False

model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 10)
optimizer = optim.SGD(
    (p for p in model.parameters() if p.requires_grad),
    lr=0.001
)
```

I then unfroze the last feature block (`features[12]`) before finally making all the parameters trainable. The lab used SGD in all three stages.

| Stage | Trainable layers | Learning rate | Epochs | Validation accuracy |
|---|---|---:|---:|---:|
| Feature extraction | Classifier | 0.001 | 1 | 82.6% |
| Partial fine-tuning | Classifier and last feature block | 0.00001 | 1 | 84.0% |
| Full fine-tuning | Entire network | 0.0001 | 1 | 78.1% |

Partial fine-tuning gave the best result in this sequence. A possible explanation for the drop from 84.0% to 78.1% is that updating the entire network at a tenfold higher learning rate disturbed useful pretrained features. The stages continued from one another, so the effect of unfreezing cannot be isolated from the learning-rate change.

Freezing parameters also does not freeze BatchNorm's running statistics. If the backbone should remain completely fixed, its evaluation mode needs to be maintained even when the classifier is being trained.

### Image authenticity classification

In the FakeFinder assignment, I adapted a pretrained MobileNetV3 Large to distinguish real and generated images. The balanced dataset contained 5,000 training and 1,000 validation images.

After one epoch, validation accuracy was 85.3%, with precision and recall both around 85%. This was a useful application of transfer learning to a binary classification problem. The result is specific to the course dataset.

## ResNet: residual learning

What distinguishes a residual block from a plain sequence of convolutional layers is the shortcut connection. Instead of learning the entire output from scratch, the block learns a transformation that is added to the existing representation.

Before the output activation, the identity-shortcut case is:

$$
y=F(x)+x,\qquad \frac{\partial y}{\partial x}=\frac{\partial F(x)}{\partial x}+I.
$$

The identity term gives gradients an additional path through the network. In the implementation below, ReLU is applied after the addition, so its derivative still affects the gradient. If the input and output shapes differ, a projection shortcut can align them using a 1 x 1 convolution.

A simplified version of the residual block studied in the course:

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

## DenseNet: feature reuse through concatenation

DenseNet reuses earlier features by concatenating channels rather than adding tensors. Each layer in a dense block receives the features from all preceding layers:

$$
x_l=H_l([x_0,x_1,\ldots,x_{l-1}]).
$$

With initial channel count $C_0$, growth rate $k$ and $L$ layers, the output has $C_0+Lk$ channels. For example, four initial channels and a growth rate of two produce sixteen channels after six layers. A transition layer with compression factor 0.5 reduces that width to eight.

The DenseNet lab used a bottleneck design: a 1 x 1 convolution controls the intermediate channel width before a 3 x 3 convolution produces the new features.

```python
import torch

class DenseLayer(nn.Module):
    def __init__(self, in_channels, growth_rate=32, bn_size=4):
        super().__init__()
        hidden = bn_size * growth_rate
        self.features = nn.Sequential(
            nn.BatchNorm2d(in_channels),
            nn.ReLU(),
            nn.Conv2d(in_channels, hidden, 1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU(),
            nn.Conv2d(hidden, growth_rate, 3, padding=1, bias=False),
        )

    def forward(self, x):
        return torch.cat((x, self.features(x)), dim=1)
```

Unlike residual addition, the input width increases at each dense layer. Transition layers reduce the channel count and spatial resolution, which helps control this growth.

### Land-use classification

I worked with the UC Merced aerial image dataset (2,100 images, 21 classes), using 1,680 images for training and 420 for validation. The custom DenseNet used block depths of 6, 12, 24 and 16, a growth rate of 32 and a compression factor of 0.5.

Both models used 224 x 224 images, batch size 32 and Adam with a learning rate of 0.001.

| Model | Training epochs | Validation accuracy |
|---|---:|---:|
| Custom DenseNet | 20 | 76.9% |
| Pretrained DenseNet-121 with adapted classifier | 5 | 86.9% |

The pretrained model achieved ten percentage points higher validation accuracy with fewer training epochs. I found the comparison particularly useful for understanding how pretrained feature extraction can help on a relatively small image dataset.

## MobileNet: efficient inverted residual blocks

In the custom architecture assignment, I built a compact backbone inspired by MobileNetV2. The main idea was to expand the channels, apply a depthwise convolution and project the features back to a smaller number of channels. The exercise used a projected shortcut when shapes differed and a ReLU after the addition.

The parameter cost explains why separating spatial filtering from channel mixing is useful. For a kernel of size $K$, $C$ input channels and $D$ output channels, excluding bias:

$$
P_{\mathrm{standard}}=K^2CD,\qquad
P_{\mathrm{separable}}=K^2C+CD.
$$

For 48 input channels, 16 output channels and a 3 x 3 kernel, a standard convolution has 6,912 weights. The corresponding depthwise and pointwise convolutions have 1,200 weights in total. This reduces the weights for these operations by roughly 83%, though inference speed depends on the hardware.

The grouped convolution implements independent spatial filtering:

```python
spatial = nn.Conv2d(48, 48, 3, padding=1, groups=48, bias=False)
pointwise = nn.Conv2d(48, 16, 1, bias=False)

expanded_features = torch.randn(1, 48, 16, 16)
features = pointwise(spatial(expanded_features))
```

The first standalone inverted residual block I tested took 16 channels, expanded to 48 and projected back to 16. The parameter count, including BatchNorm weights and biases, was 2,192:

| Component | Convolution weights | BatchNorm parameters |
|---|---:|---:|
| Expansion | 768 | 96 |
| Depthwise convolution | 432 | 96 |
| Projection | 768 | 32 |

The backbone combined a stride-2 stem and three inverted residual blocks, each with a stride of two:

| Stage | Expansion factor | Output shape (C, H, W) | Parameters |
|---|---:|---|---:|
| Input | - | 3 x 64 x 64 | - |
| Stem | - | 16 x 32 x 32 | 464 |
| Block 1 | 3 | 24 x 16 x 16 | 3,024 |
| Block 2 | 3 | 32 x 8 x 8 | 5,864 |
| Block 3 | 6 | 64 x 4 x 4 | 23,232 |

The backbone contained 32,584 trainable parameters, including the projected shortcuts. Global average pooling produced a 64-dimensional feature vector. I later used this representation for classification and image retrieval, as described in [similarity learning](05-similarity-learning.md).

---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
