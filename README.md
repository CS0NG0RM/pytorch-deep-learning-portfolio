# Technical documentation

This is the detailed technical record behind my PyTorch learning portfolio. I organized it by capability rather than course chronology. The chapters preserve the mathematics, experiments, illustrative code and limitations of the original journal.

[Back to portfolio overview](../README.md)

## Chapters

1. [Tensors, neural networks and classification](01-fundamentals.md)
2. [Data management and reliable datasets](02-data-management.md)
3. [Computer vision and custom CNN architectures](03-computer-vision.md)
4. [Training engineering and experimentation](04-training-engineering.md)
5. [Similarity learning and image retrieval](05-similarity-learning.md)
6. [CNN interpretability and receptive fields](06-interpretability.md)
7. [Diffusion and image generation](07-diffusion.md)
8. [Transformers and natural language processing](08-transformers-and-nlp.md)
9. [Model lifecycle, experiment tracking and interoperability](09-model-lifecycle-and-export.md)
10. [Model compression and quantization](10-model-compression.md)
11. [Case study: optimizing a street-classification model](11-smart-fleet-case-study.md)
12. [Experiment ledger and engineering lessons](12-experiments-and-engineering-lessons.md)

## Progress and scope

| Course | Status at checkpoint | Topics |
|---|---|---|
| PyTorch: Fundamentals | Completed — 12 December 2026 | Tensors, autograd, regression, classification, datasets, CNNs and debugging |
| PyTorch: Techniques and Ecosystem Tools | Completed — 14 December 2026 | Hyperparameter optimization, TorchVision, transfer learning, NLP and efficient training |
| PyTorch: Advanced Architectures and Deployment | 91% — in progress (last dashboard reading) | Custom architectures, vision, generative AI, Transformers, translation, lifecycle management, interoperability, pruning and quantization |
| **Professional certificate** | **97% overall (last dashboard reading)** | Certificate series not yet completed |

The first two course certificates display course durations of 24h15m and 33h01m respectively. These are certificate-listed durations, not a measurement of my personal study time. The third course dashboard recorded 48 of 53 required lessons and 6 of 8 graded assessments completed at the last dashboard reading, before the final Smart Fleet assignment run.

### Learning objectives

- Understand the mathematical and computational foundations of model training.
- Build neural networks from reusable PyTorch components instead of relying exclusively on prebuilt architectures.
- Design reliable data pipelines for numerical, image and textual inputs.
- Evaluate models using appropriate metrics and investigate generalization failures.
- Adapt pretrained networks to specialized tasks.
- Improve computational efficiency through profiling, data loading, precision and gradient accumulation.
- Learn how to inspect internal representations, model predictions and generative inference.
- Build a foundation for independently developed, reproducible ML systems and eventual deployment.

## Technical stack

| Area | Tools / concepts studied |
|---|---|
| Core computation | Python, PyTorch, tensors, autograd, `torch.nn`, `torch.optim` |
| Data engineering | `Dataset`, `DataLoader`, sampling, batching, transformations, device transfers |
| Computer vision | TorchVision, PIL, CNNs, ResNet, DenseNet, MobileNet, EfficientNet |
| NLP | Hugging Face Transformers, tokenization, GloVe embeddings, DistilBERT |
| Model optimization | Optuna, Adam/AdamW, SGD, schedulers, regularization, weighted losses |
| Training infrastructure | Lightning, DataModules, callbacks, PyTorch Profiler, mixed precision |
| Evaluation | Accuracy, precision, recall, F1, confusion matrices, retrieval distances |
| Interpretability | Activation hooks, saliency maps, Grad-CAM, receptive fields |
| Generative AI | Diffusion, latent space, Hugging Face Diffusers, Stable Diffusion |
| Experiment tracking | MLflow, Lightning callbacks, metrics, model checkpoints, artifacts and run queries |
| Deployment preparation | PyTorch serialization, metadata, ONNX graph export, ONNX Runtime, TensorFlow SavedModel conversion, unstructured/structured/global pruning, static/dynamic PTQ and QAT (including completed quantization experiments) |


## Attribution and reproducibility

**Course:** DeepLearning.AI, *PyTorch for Deep Learning* Professional Certificate. The coursework, datasets, model weights, notebook templates and graded tasks belong to their respective creators and providers. The technical explanations here are original summaries based on my learning record, prepared with AI assistance.

The results were compiled from course transcripts, the earlier learning journal, recorded notebook outputs and the conversation's grading feedback. Representative notebook sources include:

- Course 1: the tensor, MNIST/EMNIST, data-management, nature-CNN and debugging labs and module assignments.
- Course 2: tuning/metrics, schedulers, Optuna, TorchVision, transfer learning, tokenization, embeddings, text classification, DataLoader, profiling and optimization labs.
- Course 3: Siamese network and DenseNet labs, fashion classification/visual search assignment, the CNN visualization and saliency/activation-map notebooks, and the executed Stable Diffusion/DDPM notebook, and the fruit quality inspection and generation assignment (C3M2), and the self-attention, encoder and decoder labs (C3M3), the English–German translation assignment (C3M3_Assignment.ipynb), and the executed MLflow/Lightning CIFAR-10 lab (C3_M4_Lab_1_mlflow.ipynb). The ONNX section includes the executed export and cross-framework conversion lab (C3_M4_Lab_2_onnx.ipynb); the pruning section includes the executed final comparison (C3_M4_Lab_3_pruning (1).ipynb), and the quantization and QAT section combines the supplied lectures and illustrative calculations with the completed CNN and BLIP experiments (C3_M4_Lab_4_quantization (3).ipynb). The Smart Fleet capstone section uses the supplied StreetClassifier exercise descriptions, code excerpts and execution logs from the conversation; the final grader result has not been supplied.

The notebook training and inference runs were not independently rerun for this document. The Stable Diffusion seed comparison was independently checked against the embedded image pixels, as were the ONNX and TensorFlow prediction grids. It is not a complete executable repository and contains only illustrative code. Recorded results are identified where evidence was available; absent outputs, unresolved grading issues and upcoming work are not treated as verified achievements.

Before public publication, review the applicable course terms, dataset and model licences. Do not upload course-provided graded solutions, private notebooks, restricted datasets or pretrained weights without permission. A public portfolio should contain independent implementations, appropriately attributed resources and honest descriptions of AI assistance and experimental limitations.

---

*Checkpoint recorded 20 December 2026. Learning and validation continue.*
