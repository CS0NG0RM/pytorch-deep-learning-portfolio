# PyTorch Deep Learning Portfolio

## About this repository

I created this repository to document what I learned throughout the DeepLearning.AI PyTorch for Deep Learning Professional Certificate, covering applied machine learning and AI, from neural network training to model optimization and deployment.

My focus was on building practical deep learning skills: preparing data, training and evaluating models, adapting pretrained networks, working with computer vision and NLP, and preparing models for deployment. The chapters include selected Python examples, relevant mathematical explanations and observations from the coursework.

## Technical documentation

- [Tensors, neural networks and classification](01-fundamentals.md)
- [Data management and reliable datasets](02-data-management.md)
- [Computer vision and custom CNN architectures](03-computer-vision.md)
- [Training engineering and experimentation](04-training-engineering.md)
- [Similarity learning and image retrieval](05-similarity-learning.md)
- [CNN interpretability and receptive fields](06-interpretability.md)
- [Diffusion and image generation](07-diffusion.md)
- [Transformers and natural language processing](08-transformers-and-nlp.md)
- [Model lifecycle, experiment tracking and interoperability](09-model-lifecycle-and-export.md)
- [Model compression and quantization](10-model-compression.md)
- [Case study: optimizing a street-classification model](11-smart-fleet-case-study.md)

## What stood out

The most useful part of the course for me was understanding how architecture, numerical precision and hardware interact. In the street-classification experiment, quantization-aware training reduced the model size by about 75% and produced a roughly threefold CPU inference speedup. Applying dynamic quantization to BLIP also reduced its size substantially and nearly halved the inference time for the example.

I also saw that pruning weights does not automatically make a dense model faster. Both pruning and selective dynamic quantization showed why an optimization should be evaluated on the target hardware rather than assumed to work.

The [model compression chapter](10-model-compression.md) and [Smart Fleet case study](11-smart-fleet-case-study.md) contain the technical details. These are coursework benchmarks, not production performance claims.

## Technology stack

- Python, PyTorch and TorchVision
- PyTorch Lightning
- Hugging Face Transformers and Diffusers
- ONNX and ONNX Runtime
- MLflow and Optuna
- NumPy and Matplotlib

## Broader perspective

My interest in deep learning extends beyond model development itself. I am particularly interested in how machine learning models interact with data pipelines, computing infrastructure and larger information systems.

A model that performs well experimentally still needs reliable data, appropriate deployment infrastructure, version management, monitoring and reproducible evaluation before it can become a dependable component of a real-world system.

## Attribution and reproducibility

This repository is based on the DeepLearning.AI PyTorch for Deep Learning Professional Certificate. Course-provided datasets, architectures and exercises belong to their respective creators. The explanations and experimental interpretations were prepared with AI assistance as part of my learning process.

Recorded coursework results are distinguished from independently reproduced implementations. The selected code examples are concise, AI-assisted illustrations of techniques covered in the course, not full assignment solutions or independently reproduced experiments. The individual chapters explain the evaluation conditions where relevant.
