# Tensors, neural networks and classification

I worked on travel-time regression, handwritten digit classification and handwritten letter classification to understand how PyTorch handles numerical data, model training and evaluation.

[Back to portfolio overview](README.md)

## Tensors and regression

One useful distinction in PyTorch is between matrix multiplication and element-wise operations. The shapes of the tensors determine how the operations are performed, while autograd tracks the differentiable operations needed for backpropagation.

For a scalar linear model $\hat y=wx+b$, the mean squared error and gradient-descent update are:

$$
L=\frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)^2,\qquad
w_{\mathrm{new}}=w-\eta\frac{\partial L}{\partial w}.
$$

With input 2, target 5, initial weight 1 and fixed bias 0, the prediction is 2, the loss is 9 and the weight gradient is -12. A learning rate of 0.1 changes the weight to 2.2, giving a prediction of 4.4 and squared error of 0.36. Autograd calculates the gradient; the optimizer uses it to update the parameter.

Tensor shapes are particularly important in regression. Subtracting a target of shape `(32,)` from a prediction of shape `(32, 1)` broadcasts to `(32, 32)` instead of producing 32 paired errors. Although `nn.MSELoss` warns about mismatched shapes, broadcasting itself is a valid tensor operation. Matching the target shape to the prediction prevents this mistake.

## Travel-time prediction

In the introductory regression lab, I fitted a linear model to distance and travel duration. Combining observations from different travel modes without adding explanatory features resulted in a much larger training error. The exercise showed why feature selection matters even when the optimization works.

The subsequent course assignment used 100 observations and four inputs: distance, hour of day, whether the day was a weekend and whether it was during weekday rush hour. Distance and hour were standardized; the two indicator features remained binary.

I used an MLP with two hidden layers of 64 and 32 units, ReLU activations, MSE loss and SGD with a learning rate of 0.01. The network contained 2,433 trainable parameters.

The following training pattern uses the same architecture and optimizer:

```python
import torch
from torch import nn

model = nn.Sequential(
    nn.Linear(4, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 1),
)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
criterion = nn.MSELoss()

def train_batch(features, targets):
    model.train()
    optimizer.zero_grad()
    prediction = model(features)
    loss = criterion(prediction, targets.reshape_as(prediction))
    loss.backward()
    optimizer.step()
    return loss.item()
```

The two nonlinear activations allow the network to learn interactions between features. Without nonlinearities, a sequence of affine layers is equivalent to a single affine transformation.

Selected training results from the assignment:

| Epoch | Training MSE |
|---:|---:|
| 5,000 | 3.09 |
| 15,000 | 1.12 |
| 30,000 | 0.39 |

The reported MSE measures the fit on the training data.

## Classification: MNIST and EMNIST

I used cross-entropy to train classifiers from raw logits. Softmax converts the logits $z$ into class probabilities, and cross-entropy evaluates the probability assigned to the true class:

$$
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}},\qquad L=-\log p_{\mathrm{true}}.
$$

A true-class probability of 0.8 produces a loss of approximately 0.22, whereas a probability of 0.1 produces a loss of approximately 2.30. The loss increases as the probability of the correct class approaches zero. This also explains why accuracy and loss need not improve together. PyTorch's cross-entropy takes logits directly, so applying softmax before the loss is unnecessary.

### MNIST digit classification

The MNIST lab used 60,000 training images and 10,000 test images. I flattened each grayscale 28 x 28 image into 784 features and used a hidden layer of 128 units followed by ten output logits. Training used Adam at 0.001, a batch size of 64 and five epochs.

A compact reconstruction of the lab model and input pipeline:

```python
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])

train_data = datasets.MNIST(
    "data", train=True, download=True, transform=transform
)
train_loader = DataLoader(train_data, batch_size=64, shuffle=True)

classifier = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)
optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()
```

The lab's test accuracy increased from about 95.9% in the first epoch to 97.5% in epoch four. It was still about 97.5% in the fifth epoch. Continued training did not necessarily improve performance on unseen samples.

### Evaluating classifiers

Evaluation mode controls dropout and batch-normalization behavior, while `torch.no_grad()` disables gradient tracking during evaluation. Keeping evaluation separate from training helped clarify how to measure classification accuracy correctly across batches.

```python
def evaluate(model, loader, device, label_offset=0):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device) - label_offset
            predicted = model(images).argmax(dim=1)
            correct += (predicted == labels).sum().item()
            total += labels.numel()
    return correct / total
```

The function assumes the model is already on the specified device. For MNIST the label offset is zero; for the EMNIST letters split it is one.

Both classification labs evaluated their test split after each epoch. The distinction between training, validation and test subsets is covered in the [data management chapter](02-data-management.md).

### EMNIST letter classification

The EMNIST assignment extended the classification problem to 26 letters, using 124,800 training images and 20,800 test images. I used two hidden layers of 256 and 128 units, Adam at 0.001, a batch size of 64 and ten epochs. The notebook set the PyTorch seed to 42.

The letters split uses labels 1 to 26, whereas cross-entropy expects class indices 0 to 25 for a 26-output classifier. I subtracted one from the labels during training and evaluation. I also examined image orientation: the notebook used rotation and vertical flipping to display letters upright. Visualization orientation and the consistent orientation of training inputs are distinct issues.

| Measurement | Result |
|---|---:|
| Initial training loss | 0.60 |
| Final training loss | 0.15 |
| Final training accuracy | 94.5% |
| Final test accuracy | 90.4% |
| Best observed test accuracy | 91.0% |

Per-letter accuracy was more informative than the overall score. For example, accuracy for M was about 97%, but for L it was only about 62%; G and I also performed below the overall average. This was a useful reason to inspect class-specific performance rather than relying on a single accuracy figure.

## What I took from these exercises

Building and evaluating these small networks made the training workflow more concrete: aligning tensor dimensions, selecting a suitable loss function, constructing model layers and separating parameter updates from evaluation. The regression and classification experiments also showed the importance of interpreting a metric in the context of how it was measured.

Coursework references: `C1M1_Assignment.ipynb` (travel-time regression), `C1_M2_Lab_1_mnist_classifier.ipynb` (MNIST lab), and `C1M2_Assignment.ipynb` (EMNIST classification). The reported measurements are rounded from notebook outputs. Code examples focus on the relevant implementation patterns.

---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
