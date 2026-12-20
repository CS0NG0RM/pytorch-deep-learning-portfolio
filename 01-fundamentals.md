# Tensors, neural networks and classification

I started by connecting tensor computation, automatic differentiation and numerical optimization to the complete training lifecycle.

[Documentation index](README.md) · [Portfolio overview](../README.md)

## Module 1 — Tensors, regression and neural network foundations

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

For one example with input 2, target 5, initial weight 1 and fixed bias 0, the prediction is 2, the loss is 9 and the weight gradient is −12. A learning rate of 0.1 updates the weight to 2.2, giving a prediction of 4.4 and squared error of 0.36. This is a worked example, not a notebook result. It explains what autograd and an optimizer actually automate: differentiating the objective and changing the parameter in the direction that locally reduces it.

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

This is a standalone illustrative pattern, not the exact graded exercise.

### Practical work: travel-time prediction

The introductory regression lab used four distance observations and a single linear layer. After 500 epochs of SGD at a learning rate of 0.01, the recorded MSE was approximately 0.0264 and the prediction for a seven-mile journey was 37.1 minutes. Combining different travel modes without appropriate explanatory features produced a much larger error (MSE approximately 179.26). This illustrated why data representation and model assumptions matter as much as optimization.

A nonlinear example introduced a 1 → 3 → 1 network with ten trainable parameters. Feature standardization using training-set statistics helped put numerical variables on comparable scales.

The graded travel-time regression task extended the inputs to distance, hour, weekend and rush-hour indicators. The 4 → 64 → 32 → 1 network contained 2,433 trainable parameters. The recorded training MSE was 0.3854 after 30,000 epochs (RMSE approximately 0.621). All four local tests passed. This was an in-sample fit, not a demonstrated out-of-sample forecasting error.

## Module 2 — Classification and the training lifecycle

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

### MNIST digit classification

The MNIST experiment used 60,000 training and 10,000 test images. Images were grayscale, 28 × 28 pixels, normalized with mean 0.1307 and standard deviation 0.3081. A flattened 784 → 128 → 10 MLP had 101,770 parameters.

Recorded test accuracy by epoch:

| Epoch | Accuracy |
|---:|---:|
| 1 | 95.87% |
| 2 | 96.99% |
| 3 | 97.32% |
| 4 | 97.53% |
| 5 | 97.47% |

This example distinguished continued training from guaranteed improvement in generalization.

### EMNIST letter classification

The letter classifier used 124,800 training and 20,800 test images across 26 classes. Dataset labels were shifted from one-based indexing to zero-based indices for cross-entropy.

The 784 → 256 → 128 → 26 model had 237,210 parameters. Adam with learning rate 0.001 was used for ten epochs.

- Training loss fell from approximately 0.599 to 0.148.
- Final training accuracy: 94.46%.
- Final test accuracy: 90.38%.
- Best recorded test accuracy: 90.99% at epoch eight.
- All five local exercise tests passed.

Per-class results exposed errors obscured by overall accuracy. For example, the model was more successful with M (96.75%) than L (61.75%). Ambiguous handwritten shapes, label conventions and image quality affect classification. Repeated evaluation on a nominal test set is not a substitute for maintaining a final untouched holdout.

---

Course-based learning record. See the [source and reproducibility notes](README.md#attribution-and-reproducibility) for scope and limitations.
