# Training engineering and experimentation

I explored how hyperparameter choices, data loading, profiling and precision affect both training quality and the resources required to achieve it.

[Back to portfolio overview](README.md)

## Hyperparameter optimization and experimentation

Model quality depends on choices that are not learned directly by backpropagation: learning rate, batch size, architecture, number of epochs, weight decay and scheduling.

Metric selection is part of problem formulation:

| Metric | What it measures |
|---|---|
| Accuracy | Fraction of predictions that are correct |
| Precision | Fraction of predicted positives that are actually positive |
| Recall | Fraction of actual positives that are retrieved |
| F1 | Harmonic mean of precision and recall |
| Macro F1 | Equal-weight mean of class-wise F1; emphasizes minority classes |
| Micro F1 | Aggregates decisions across classes; for ordinary single-label multiclass classification it equals accuracy |
| Weighted F1 | Class-wise F1 averaged according to class support |

For one class, precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2PR / (P + R). A confusion matrix exposes patterns of false positives and false negatives.

A simple metric example: with 80 true positives, 20 false positives and 40 false negatives, precision is 80%, recall is 67%, and F1 is about 73%. Accuracy alone would also require the true-negative count. This matters in imbalanced classification where a high overall accuracy can conceal poor minority-class detection.

### Schedulers and automated search

- Step-based decay lowers the learning rate at predefined intervals.
- Reduce-on-plateau responds to a monitored metric that stops improving.
- Cosine annealing gradually changes the learning rate across a planned schedule.
- Optuna supports trial-based optimization, parameter sampling and objective functions.
- Search spaces may include learning rate, hidden width, dropout, batch size or optimizer choice.
- Training speed, memory and model quality are separate objectives; an efficient choice need not maximize accuracy alone.

I used learning-rate scheduling and Optuna to compare configurations. The exercise reinforced that the search objective, especially on imbalanced datasets, matters more than simply optimizing overall accuracy.

A shortened example of a trial-based search separates the validation objective from the hyperparameter configuration:

```python
import optuna

def objective(trial):
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    model = build_classifier(dropout=dropout)
    return train_and_validate(model, lr=lr)

study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=20)
```

The two helper functions represent the model construction and training loop. Each trial should start with fresh parameters and return an agreed validation metric, rather than use the test set for model selection.

## Efficient training pipelines

Training performance is an end-to-end systems problem. Storage, CPU preprocessing, RAM, data transfer, GPU execution and optimization all affect throughput.

The data pipeline reads samples from storage, prepares and batches them on the CPU, and transfers the tensors to the accelerator for the forward pass, loss calculation and parameter update.

### DataLoader optimization

| Parameter | Effect | Potential trade-off |
|---|---|---|
| num_workers | Parallel sample preparation | CPU, process and memory overhead |
| batch_size | Samples processed together | GPU memory usage and optimization dynamics |
| pin_memory | Page-locked host buffers for transfers | Additional allocation/transfer overhead |
| prefetch_factor | Batches scheduled ahead per worker | Extra RAM consumption |

A larger worker count is not inherently better. A prefetch factor of two with six workers schedules approximately twelve batches ahead; it is applicable to multiprocessing loaders, not a zero-worker loader. Pinned memory is most relevant to accelerated transfers; nonblocking device copies can help enable overlap in suitable pipelines.

In a CIFAR-10 benchmark, increasing the worker count from zero to four reduced the average epoch time from about 10 to 6 seconds. Other settings offered smaller improvements. I learned to measure data loading and preprocessing before assuming GPU computation is the bottleneck.

### Profiling and Lightning

Profiling identifies actual bottlenecks instead of guessing. The PyTorch Profiler records CPU/GPU operations, execution duration, memory and optionally code traces.

A scheduled profile with two wait steps, two warm-up steps and ten active steps isolates a short representative training window (14 steps in total).

Lightning structures training around three components:

- **LightningModule:** forward pass, training and validation logic, metrics, optimizer and scheduler.
- **LightningDataModule:** data preparation, setup, transforms and loaders.
- **Trainer:** execution, device placement, training lifecycle, precision, callbacks and logging.

Profiling a baseline and a narrower CNN illustrated how architecture and execution overhead affect training throughput.

### Mixed precision and gradient accumulation

Mixed precision uses lower precision for suitable operations while retaining higher precision where needed for stability. This can reduce memory and improve accelerator throughput. FP16 has a narrower numerical range than FP32; mixed-precision implementations use scaling or other safeguards as appropriate.

Gradient accumulation processes several micro-batches before one optimizer update. On a single device, the nominal effective batch size is:

$$
B_{\mathrm{effective}}=B_{\mathrm{micro}}\times n_{\mathrm{accumulation}}.
$$

In distributed training the device count also affects this relationship. Accumulation reduces activation memory but does not reduce every source of memory usage, and batch normalization operates on individual micro-batches. Results need not be numerically identical to a physically larger batch.

Using mixed precision and smaller micro-batches with gradient accumulation reduced peak allocated GPU memory by roughly two-thirds in the lab, with a small observed change in validation accuracy. This is allocated memory, not total GPU memory use.

With Lightning, the same optimization choices can be expressed through the trainer configuration rather than manually rewriting the training loop.

```python
from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import EarlyStopping

trainer = Trainer(
    accelerator="gpu",
    devices=1,
    precision="16-mixed",
    accumulate_grad_batches=4,
    callbacks=[EarlyStopping(monitor="val_loss", mode="min", patience=3)],
)
trainer.fit(lightning_model, datamodule=data_module)
```

This example assumes a compatible GPU and a LightningModule that logs validation loss. Four micro-batches of 16 samples give a nominal batch of 64 for each full optimizer update.

### Practical project: chest X-ray classification

A course-provided pediatric chest X-ray dataset was organized into normal, bacterial pneumonia and viral pneumonia categories. The balanced subsets contained 4,014 training and 444 validation images. Nine additional images were provided for qualitative unseen-example demonstrations.

The architecture used a pretrained ResNet-18 with a new classification head, cross-entropy, multiclass accuracy, an optimizer and learning-rate scheduler. The DataModule encapsulated separate training and validation transformations. Early stopping monitored validation accuracy and could stop training when improvement stalled or a threshold was passed.

**Scope:** this is an educational classification exercise. It does not establish diagnostic safety, clinical validity or real-world ability to distinguish pneumonia causes. Balancing class counts is not proof of fairness or representative performance. The model is not a clinical tool.

---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
