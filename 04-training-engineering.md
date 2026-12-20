# Training engineering and experimentation

I explored how hyperparameter choices, data loading, profiling and precision affect both training quality and the resources required to achieve it.

[Documentation index](README.md) · [Portfolio overview](../README.md)

## Module 1 — Hyperparameter optimization and experimentation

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

A simple metric example: with 80 true positives, 20 false positives and 40 false negatives, precision is 80%, recall is 66.67%, and F1 is about 72.73%. Accuracy alone would also require the true-negative count. This matters in imbalanced classification where a high overall accuracy can conceal poor minority-class detection.

### Schedulers and automated search

- Step-based decay lowers the learning rate at predefined intervals.
- Reduce-on-plateau responds to a monitored metric that stops improving.
- Cosine annealing gradually changes the learning rate across a planned schedule.
- Optuna supports trial-based optimization, parameter sampling and objective functions.
- Search spaces may include learning rate, hidden width, dropout, batch size or optimizer choice.
- Training speed, memory and model quality are separate objectives; an efficient choice need not maximize accuracy alone.

Recorded lab outcomes included a learning-rate experiment where 0.001 achieved 58.5% validation accuracy. In an imbalanced-data experiment, batch size 64 gave the best recorded macro F1 (69.87%), while batch size 128 reached 71.59% accuracy. A plateau scheduler reached 61.25% validation accuracy in its comparison, and a 20-trial CIFAR experiment reached 63.1%. An apple-classification TPE search reached 91.25% macro F1; the corresponding grid comparison was incomplete. These are separate lab contexts and should not be compared as one leaderboard.

The FakeFinder graded project constructed and tuned a custom image classifier. All four local exercise tests passed; the earlier study record reports a best result of 73.2%. Search and evaluation must be interpreted within the corresponding dataset and split.

## Module 4 — Efficient training pipelines

Training performance is an end-to-end systems problem. Storage, CPU preprocessing, RAM, data transfer, GPU execution and optimization all affect throughput.

```
Storage → Dataset → CPU workers → Batched tensors → Accelerator
                                                   ↓
                                   Forward → Loss → Backward → Update
```

### DataLoader optimization

| Parameter | Effect | Potential trade-off |
|---|---|---|
| num_workers | Parallel sample preparation | CPU, process and memory overhead |
| batch_size | Samples processed together | GPU memory usage and optimization dynamics |
| pin_memory | Page-locked host buffers for transfers | Additional allocation/transfer overhead |
| prefetch_factor | Batches scheduled ahead per worker | Extra RAM consumption |

A larger worker count is not inherently better. A prefetch factor of two with six workers schedules approximately twelve batches ahead; it is applicable to multiprocessing loaders, not a zero-worker loader. Pinned memory is most relevant to accelerated transfers; nonblocking device copies can help enable overlap in suitable pipelines.

Recorded CIFAR-10 benchmark observations:

| Setting | Average epoch time |
|---|---:|
| 0 workers | 9.91 s |
| 4 workers | 5.58 s |
| Batch size 16 | 7.03 s |
| Batch size 512 | 4.61 s |
| Pinning disabled / enabled | approximately 4.67 s each |
| Prefetch factor 2 | 4.63 s |
| Custom: 2 workers, batch 64, prefetch 1 | 7.09 s |
| Custom: same setup, prefetch 2 or 4 | approximately 7.41 s |

These values are separate parameter sweeps, not a single combined optimal configuration. The lab used warm-up epochs followed by averaging to reduce startup effects. Shared cloud hardware introduces variability. Pinning and larger prefetch queues showed little benefit in the recorded runs.

### Profiling and Lightning

Profiling identifies actual bottlenecks instead of guessing. The PyTorch Profiler records CPU/GPU operations, execution duration, memory and optionally code traces.

A scheduled profile with two wait steps, two warm-up steps and ten active steps isolates a short representative training window (14 steps in total).

Lightning structures training around three components:

- **LightningModule:** forward pass, training and validation logic, metrics, optimizer and scheduler.
- **LightningDataModule:** data preparation, setup, transforms and loaders.
- **Trainer:** execution, device placement, training lifecycle, precision, callbacks and logging.

Recorded profiler-step totals across the active window were 648.28 ms for a baseline CNN and 192.82 ms for an efficient model. The latter used narrower convolutional layers. Differences in profiling runs were not fully controlled, so the numbers cannot isolate the architecture's effect. Baseline validation accuracy was 75.84%; the efficient model's final result was not preserved.

### Mixed precision and gradient accumulation

Mixed precision uses lower precision for suitable operations while retaining higher precision where needed for stability. This can reduce memory and improve accelerator throughput. FP16 has a narrower numerical range than FP32; mixed-precision implementations use scaling or other safeguards as appropriate.

Gradient accumulation processes several micro-batches before one optimizer update. On a single device, the nominal effective batch size is:

```text
effective_batch_size = micro_batch_size × accumulation_steps
```

In distributed training the device count also affects this relationship. Accumulation reduces activation memory but does not reduce every source of memory usage, and batch normalization operates on individual micro-batches. Results need not be numerically identical to a physically larger batch.

The six recorded Lightning experiments kept the nominal effective batch size at 256:

| Precision | Micro-batch | Accumulation | Peak allocated GPU memory | Validation accuracy |
|---|---:|---:|---:|---:|
| FP32 | 256 | 1 | 172.05 MiB | 72.16% |
| Mixed FP16 | 256 | 1 | 109.44 MiB | 72.25% |
| FP32 | 128 | 2 | 103.35 MiB | 72.72% |
| FP32 | 64 | 4 | 69.35 MiB | 72.90% |
| Mixed FP16 | 128 | 2 | 75.68 MiB | 70.17% |
| Mixed FP16 | 64 | 4 | 57.58 MiB | 71.80% |

The final configuration reduced recorded peak allocation by approximately 66.5% versus the FP32 baseline, while accuracy was 0.36 percentage points lower. These are allocated-memory readings, not total physical GPU consumption. Repeated runs would be necessary to distinguish variation from systematic accuracy effects.

### Practical project: chest X-ray classification

A course-provided pediatric chest X-ray dataset was organized into normal, bacterial pneumonia and viral pneumonia categories. The balanced subsets contained 4,014 training and 444 validation images. Nine additional images were provided for qualitative unseen-example demonstrations.

The architecture used a pretrained ResNet-18 with a new classification head, cross-entropy, multiclass accuracy, an optimizer and learning-rate scheduler. The DataModule encapsulated separate training and validation transformations. Early stopping monitored validation accuracy and could stop training when improvement stalled or a threshold was passed.

An initial autograder submission achieved 60/80 because the training call did not match the expected positional argument interface. The fix was to pass the model and DataModule as the two positional arguments specified by the exercise, and the local tests subsequently passed. This was an interface-contract error rather than a model architecture defect. Final grader evidence and final training metrics were not preserved in the available record, though the course was later completed.

**Scope:** this is an educational classification exercise. It does not establish diagnostic safety, clinical validity or real-world ability to distinguish pneumonia causes. Balancing class counts is not proof of fairness or representative performance. The model is not a clinical tool.

---

Course-based learning record. See the [source and reproducibility notes](README.md#attribution-and-reproducibility) for scope and limitations.
