# Tensors, neural networks and classification

I started by connecting tensor computation, automatic differentiation and numerical optimization to the complete training lifecycle.

[Back to portfolio overview](README.md)

## Tensors, regression and neural network foundations

A tensor is a multidimensional numerical array with a defined shape, data type and location (CPU or accelerator). PyTorch operations can construct a computation graph that records differentiable transformations. Automatic differentiation computes the gradients required for optimization.

Key concepts:

- Scalar, vector, matrix and higher-dimensional tensor representations.
- Indexing, slicing, reshaping, broadcasting and Boolean masks.
- Matrix multiplication versus element-wise operations.
- Tensor data types and device consistency.
- Forward computation, scalar loss, backward propagation and optimizer updates.
- Linear regression, nonlinear neural networks and activation functions.
- ReLU as a piecewise-linear transformation; without nonlinearities, stacked linear layers are equivalent to one linear operation.
- Mean squared error (MSE), gradient descent and the role of the learning rate.

A simple regression example makes the optimization process concrete. For a scalar prediction $\hat y=wx+b$, the squared-error loss and a gradient-descent update are:

$$
L=\frac{1}{n}\sum_{i=1}^{n}(\hat y_i-y_i)^2,\qquad
w_{\mathrm{new}}=w-\eta\frac{\partial L}{\partial w}.
$$

For one example with input 2, target 5, initial weight 1 and fixed bias 0, the prediction is 2, the loss is 9 and the weight gradient is -12. A learning rate of 0.1 updates the weight to 2.2, giving a prediction of 4.4 and squared error of 0.36. This is a worked example, not a notebook result. It explains what autograd and an optimizer actually automate: differentiating the objective and changing the parameter in the direction that locally reduces it.

A particularly important debugging example was subtracting a target of shape `(32,)` from a prediction of shape `(32, 1)`. Broadcasting can silently produce a `(32, 32)` matrix rather than 32 paired errors. Shape compatibility is not the same as semantic correctness.

An illustrative minimal training pattern:

```python
import torch
from torch import nn

model = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Linear(64, 1))
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

def train_batch(features, targets):
    model.train()
    optimizer.zero_grad()
    prediction = model(features)
    loss = loss_fn(prediction, targets.reshape_as(prediction))
    loss.backward()
    optimizer.step()
    return loss.item()
```

This is a standalone illustrative pattern.

### Practical work: travel-time prediction

I used distance and time-related features to predict travel duration with a small MLP. Standardizing the inputs with training-set statistics made feature scales comparable. The exercise also showed why a low training error does not establish accuracy on unseen journeys.

## Classification and the training lifecycle

Classification differs from regression by predicting scores for discrete categories rather than a continuous value.

- `nn.Module` registers parameters and submodules and defines a forward computation.
- `nn.Linear` learns affine transformations of feature vectors.
- For multiclass classification, cross-entropy consumes logits and integer class indices. Explicit softmax is not needed before this loss.
- `argmax` over the class dimension extracts predicted categories.
- Optimizers update parameters using gradients; Adam uses adaptively scaled gradient estimates.
- Evaluation mode changes dropout and batch-normalization behavior. It does not by itself disable gradient calculation.
- Ordinary validation uses `model.eval()` together with `torch.no_grad()` or inference mode.
- Training and validation performance should be tracked independently to detect overfitting.

For a multiclass model, softmax transforms logits $z$ into class probabilities, and cross-entropy penalizes low probability assigned to the correct class:

$$
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}},\qquad L=-\log p_{\mathrm{true}}.
$$

If the correct class receives probability 0.8, the loss is about 0.223; at 0.1, the loss is about 2.303. This is why a confident wrong prediction is penalized much more heavily than a confident correct one, and why accuracy and loss need not move together. PyTorch's cross-entropy accepts logits directly and performs the relevant log-softmax computation internally.

The same training principles apply to multiclass image classification. This example shows the MLP and the transition from logits to predicted class indices:

```python
classifier = nn.Sequential(
    nn.Flatten(),
    nn.Linear(28 * 28, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
)

logits = classifier(images)
loss = nn.CrossEntropyLoss()(logits, labels)
predictions = logits.argmax(dim=1)
```

Here, images are batches of grayscale MNIST tensors and labels contain integer class IDs. I found it useful to keep logits separate from probabilities: the training loss expects logits, while softmax is optional for interpreting predictions.

### MNIST digit classification

The digit classifier flattens a 28 x 28 image into 784 features, applies a hidden layer and returns ten class logits. It reached around 98% accuracy in the recorded evaluation. Repeated evaluation on the test split means this is not an untouched final test estimate.

### EMNIST letter classification

I extended the idea to 26 letter classes. EMNIST labels needed to be converted from one-based to zero-based indices for cross-entropy. Examining per-class errors rather than just overall accuracy helped me understand how visually similar handwritten characters can be confused.

---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
