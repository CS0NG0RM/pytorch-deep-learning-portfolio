# Training engineering and experimentation

[Back to portfolio overview](README.md)

## Hyperparameter search with Optuna

In the CIFAR-10 lab, I worked with a configurable CNN instead of manually selecting one architecture. Optuna sampled the number of convolutional layers, filter counts, kernel sizes, dropout and classifier width. Each trial trained a new model and returned its validation accuracy.

This is the search-space portion of the objective function:

```python
n_layers = trial.suggest_int("n_layers", 1, 3)
n_filters = [
    trial.suggest_int(f"n_filters_{i}", 16, 128)
    for i in range(n_layers)
]
kernel_sizes = [
    trial.suggest_categorical(f"kernel_size_{i}", [3, 5])
    for i in range(n_layers)
]
dropout_rate = trial.suggest_float("dropout_rate", 0.1, 0.5)
fc_size = trial.suggest_int("fc_size", 64, 256)
```

The best of 20 trials reached 63.1% validation accuracy. Its configuration was:

| Hyperparameter | Best trial |
|---|---|
| Convolutional layers | 2 |
| Filters | 76, 81 |
| Kernel sizes | 5 x 5 for both layers |
| Dropout | Approximately 0.31 |
| Classifier width | 95 |

I also explored learning-rate schedulers, including step decay, cosine annealing and reducing the learning rate when a monitored metric stops improving. A separate scheduler experiment reached approximately 61% validation accuracy with the plateau scheduler.

The choice of objective matters when using automated searches. In the apple-classification exercise, I used macro F1 rather than overall accuracy as the optimization metric. The TPE search reached about 91% macro F1.

Macro F1 gives each class equal weight:

$$
F_{1,\mathrm{macro}}=\frac{1}{C}\sum_{i=1}^{C}F_{1,i},
\qquad F_1=\frac{2PR}{P+R}.
$$

That is particularly relevant when the number of examples differs between classes, because overall accuracy can be dominated by frequent classes.

## Optimizing data loading

The CIFAR-10 DataLoader benchmark was one of the more practical efficiency exercises. I measured how long it took to iterate through the dataset at batch size 32 with different numbers of workers. The environment had CUDA available, and each configuration ran for five epochs, with the first two used for warm-up and the last three averaged.

| Number of workers | Mean dataset loading time per epoch |
|---|---:|
| 0 | 9.91 s |
| 4 | 5.58 s |

Four workers reduced loading time by about 44% compared with the main-process loader.

In separate parameter sweeps, increasing the batch size from 16 to 512 reduced loading time from about seven to five seconds. Pinned memory and larger prefetch queues made little difference in the already optimized configurations.

The important loader settings were:

- `num_workers`: how many worker processes prepare samples.
- `batch_size`: how many samples are grouped together.
- `pin_memory`: enables page-locked host buffers for device transfers.
- `prefetch_factor`: how many batches each worker prepares ahead of time.

For example, six workers with prefetch factor two can schedule around twelve batches in advance. This reduces the risk of the accelerator waiting for data, but uses additional host memory.

## Profiling with PyTorch Lightning

I compared a baseline CNN with a narrower CNN using the PyTorch Profiler through Lightning. The profiler schedule collected ten active training steps after two waiting and two warm-up steps.

Selected profiler configuration from the lab:

```python
from lightning.pytorch.profilers import PyTorchProfiler
from torch.profiler import schedule

profiler = PyTorchProfiler(
    dirpath="logs",
    filename="profile_report",
    schedule=schedule(wait=2, warmup=2, active=10, repeat=1),
    profile_memory=True,
)
```

The baseline report included convolution, convolution backward and matrix multiplication backward among the filtered model computations. The total recorded `ProfilerStep*` durations were:

| Architecture | Total profiler-step time (10 active steps) |
|---|---:|
| Baseline CNN | 648 ms |
| Narrower CNN | 193 ms |

The baseline reached roughly 76% validation accuracy. These profiling runs were not a matched accuracy and speed comparison, but they showed how to inspect the cost of the forward pass, backpropagation and optimizer steps rather than relying on epoch timing alone.

Lightning also made it easier to keep model-specific training logic in a `LightningModule`, data preparation in a `LightningDataModule`, and execution settings in a `Trainer`.

## Mixed precision and gradient accumulation

The next experiment compared precision and micro-batch size while maintaining an effective batch size of 256 on a single GPU.

Mixed precision allows suitable operations to use fewer bits, while keeping higher precision where required for numerical stability. Smaller micro-batches reduce the activation memory needed during each forward pass, and gradient accumulation combines their gradients before updating the parameters.

$$
B_{\mathrm{effective}}=B_{\mathrm{micro}}\times n_{\mathrm{accumulation}}.
$$

For instance, four micro-batches of 64 samples provide an effective batch size of 256. In a manual implementation with equally sized micro-batches, the loss must be divided by the accumulation steps to keep the gradient scale consistent. Lightning handles this automatically.

The recorded comparison was:

| Precision | Micro-batch | Accumulation steps | Peak allocated GPU memory | Validation accuracy |
|---|---:|---:|---:|---:|
| FP32 | 256 | 1 | 172 MiB | 72.2% |
| Mixed FP16 | 256 | 1 | 109 MiB | 72.3% |
| FP32 | 128 | 2 | 103 MiB | 72.7% |
| FP32 | 64 | 4 | 69 MiB | 72.9% |
| Mixed FP16 | 128 | 2 | 76 MiB | 70.2% |
| Mixed FP16 | 64 | 4 | 58 MiB | 71.8% |

At batch size 256, mixed precision alone reduced allocated memory by about 36%. Keeping FP32 but decreasing the micro-batch size to 64 reduced it by about 60%. Combining both reduced peak allocation by roughly two-thirds, with validation accuracy around 0.4 percentage points below the baseline. Differences of one or two percentage points may reflect run-to-run variation; I did not repeat the configurations across multiple seeds.

I found this useful because it showed that there is more than one way to reduce memory consumption. The combined configuration can be expressed directly in Lightning:

```python
from lightning.pytorch import Trainer

trainer = Trainer(
    accelerator="gpu",
    devices=1,
    precision="16-mixed",
    accumulate_grad_batches=4,
)
```

The DataLoader would use a batch size of 64 in this configuration. Accumulation does not exactly reproduce training on a single batch of 256, particularly when BatchNorm uses statistics from each micro-batch.

## Applying the training workflow

The chest X-ray coursework brought these components together. I worked with a pretrained ResNet-18 adapted to classify normal, bacterial pneumonia and viral pneumonia images. The course provided balanced training and validation subsets of about 4,000 and 440 images respectively.

The data module separated the training and validation transforms, while the Lightning module handled cross-entropy, classification accuracy and optimization. Early stopping monitored validation accuracy. The exercise was a demonstration of the training framework, not a clinically validated classifier.

---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
