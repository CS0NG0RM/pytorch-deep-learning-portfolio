# PyTorch Deep Learning Portfolio

## About this repository

I created this repository to document what I learned throughout the DeepLearning.AI PyTorch for Deep Learning Professional Certificate, connecting the mathematical foundations of neural networks with their implementation, training, optimization and deployment.

My objective was not simply to learn how to use PyTorch or train models with existing architectures. I wanted to understand how these architectures are constructed, how information flows through them, why particular mathematical operations are used, and how design decisions affect both predictive performance and computational efficiency.

This repository is a technical learning record that brings together theoretical explanations, implementation notes, experimental results and engineering observations.

## What I learned

### Mathematical foundations and neural networks

I started with tensor operations, linear algebra, automatic differentiation, gradient descent and backpropagation.

Understanding how gradients propagate through a computational graph helped me connect the mathematical formulation of optimization with its implementation in PyTorch. I explored how loss functions, activation functions, initialization and optimizer selection influence the learning process.

I also worked with regularization, learning rate scheduling, hyperparameter optimization and different approaches to evaluating model generalization.

### Computer vision and custom architectures

Rather than treating pretrained models as black boxes, I explored how convolutional neural networks are constructed from individual layers and reusable architectural components.

This included convolutional filters, pooling, receptive fields, residual connections, depthwise separable convolutions and inverted residual blocks.

I worked with architectures such as ResNet, DenseNet and MobileNet, studying their approaches to feature extraction, gradient propagation and parameter efficiency.

One particularly interesting observation was how the receptive field grows across consecutive layers, allowing relatively small convolutional kernels to capture progressively larger and more complex patterns.

### Representation and similarity learning

I explored how neural networks can learn meaningful representations rather than directly predict predefined classes.

Using Siamese networks, embeddings and triplet loss, I studied how models can learn a representation space in which similar inputs are positioned closer together.

This introduced applications beyond classification, including visual search, image retrieval and recommendation systems.

### Model interpretability

I investigated how gradients and internal feature representations can be used to examine a model's predictions.

Through saliency maps, class activation maps and Grad-CAM, I studied the distinction between input-level sensitivity and regional contributions derived from convolutional feature maps.

An important limitation is that these visualizations do not necessarily establish causality or guarantee that a model has learned meaningful representations.

They are useful diagnostic tools, particularly when combined with independent evaluation and error analysis.

### Generative models

I explored diffusion models and the mathematical intuition behind gradually adding noise to data and learning to reverse this process.

Working with Stable Diffusion helped me understand the relationship between latent representations, iterative denoising, text conditioning and image generation.

I also investigated how inference steps, random seeds, guidance parameters and intermediate latent representations influence generated outputs.

### Transformers and natural language processing

I studied the internal components of Transformer architectures, including token embeddings, positional information, multi-head attention, layer normalization and residual connections.

Rather than relying exclusively on pretrained language models, I worked with PyTorch's underlying architectural components to understand how encoder-only, decoder-only and encoder-decoder models differ.

One application was an English-German translation system using an encoder-decoder Transformer with approximately 12.08 million parameters.

This helped me understand how self-attention contextualizes representations, how causal masking prevents future-token leakage and how cross-attention connects source and target sequences.

### Model optimization and deployment

The final part of the certificate focused on preparing trained models for practical use.

I explored serialization, checkpointing, experiment tracking with MLflow, model export through ONNX and optimization through pruning and quantization.

This was particularly interesting because it shifted the focus from predictive accuracy alone toward the computational and operational characteristics of neural networks.

I learned that reducing the number of nonzero parameters does not automatically improve inference speed, and that quantization benefits depend heavily on the underlying architecture, supported operators and execution hardware.

## Selected experimental results

| Experiment | Recorded result |
|---|---|
| ResNet-18 quantization-aware training | 74.7% model size reduction |
| ResNet-18 CPU inference | 3.28x speedup following INT8 conversion |
| BLIP dynamic quantization | 65.4% model size reduction |
| BLIP CPU inference | Approximately 1.99x speedup |
| CNN unstructured pruning | 50% sparsity without observed accuracy loss |
| Layer fusion | Maximum numerical difference of 1.12e-8 |
| English-German translation | 12.08 million parameter Transformer |

These results come from individual coursework experiments and should be interpreted within their respective datasets, execution environments and evaluation conditions.

## An example of the engineering trade-offs

In the final model optimization assignment, I compared different approaches to improving the efficiency of a ResNet-18 street classification model.

| Optimization | Observed outcome |
|---|---|
| Unstructured pruning | Preserved accuracy at 50% sparsity, but increased inference latency |
| Dynamic linear quantization | Preserved accuracy, but did not improve inference speed |
| Layer fusion | Preserved numerical behavior on the verification inputs |
| Quantization-aware training | Reduced model size from 42.72 MB to 10.79 MB |

Following quantization-aware training and INT8 conversion, average CPU inference latency decreased from 791.0 ms to 240.9 ms per batch.

The corresponding speedup was:

$$
S = \frac{791.0}{240.9} \approx 3.28
$$

What I found particularly useful was that not every optimization produced a positive result.

Pruning introduced sparsity without physically reducing the dimensions of the weight tensors. Similarly, dynamic quantization only affected the final linear classifier, leaving the computationally expensive convolutional backbone in floating-point precision.

These observations reinforced the importance of understanding an architecture before selecting an optimization technique and measuring actual performance rather than assuming theoretical improvements will translate directly into deployment benefits.

## Technology stack

- Python
- PyTorch and TorchVision
- PyTorch Lightning
- Hugging Face Transformers and Diffusers
- ONNX and ONNX Runtime
- MLflow
- Optuna
- NumPy
- Matplotlib

## Broader perspective

My interest in deep learning extends beyond model development itself.

I am particularly interested in how machine learning models interact with data pipelines, computing infrastructure and larger information systems.

A model that performs well experimentally still needs reliable data, appropriate deployment infrastructure, version management, monitoring and reproducible evaluation before it can become a dependable component of a real-world system.

This repository represents a step toward developing that broader understanding of applied AI and model engineering.

## Attribution and reproducibility

This repository is based on the DeepLearning.AI PyTorch for Deep Learning Professional Certificate.

Course-provided datasets, architectures and exercises belong to their respective creators. The documentation and experimental interpretations were prepared with AI assistance as part of my learning process.

Recorded experimental results are distinguished from independently reproduced implementations. Where evaluation was limited, I document those limitations rather than presenting coursework benchmarks as production-validated outcomes.
