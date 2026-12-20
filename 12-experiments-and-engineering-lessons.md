# Experiment ledger and engineering lessons

I use this record to compare experiments within their own contexts, identify limitations and turn those observations into actionable engineering principles.

[Documentation index](README.md) · [Portfolio overview](../README.md)

## Experiment ledger

The following is a compact index of selected recorded observations. Metrics belong to different datasets, tasks and splits, and must not be interpreted as a cross-task ranking.

| Experiment | Recorded outcome | Evidence / limitation |
|---|---|---|
| Travel-time regression | Training MSE 0.3854 | In-sample only |
| MNIST MLP | Best test accuracy 97.53% | Test observed each epoch |
| EMNIST MLP | Best test accuracy 90.99% | Per-class differences |
| Nature CNN | Best validation accuracy approximately 80% | Notebook result |
| CIFAR Optuna search | Peak validation accuracy 63.1% | 20-trial search |
| FakeFinder transfer learning | Validation accuracy 85.3% | Curated dataset only |
| Recipe classifier, mean | Validation F1 91.50% | Separate NLP lab |
| Recipe classifier, DistilBERT | Validation F1 93.36% | Full fine-tuning lab |
| Request dispatcher | F1 0.8105 at epoch 2; 0.7885 at final epoch | First run missed final threshold |
| DataLoader benchmark | 9.91 s → 5.58 s | Zero versus four workers |
| Combined training optimization | 172.05 → 57.58 MiB peak allocated | 66.5% lower allocation; 0.36 pp less accuracy |
| Chest X-ray classifier | Course completed; final metric unavailable | Educational prototype |
| Signature verification | 50% validation accuracy | Likely degenerate embedding; unresolved |
| Satellite change detection | 83.67% accuracy, macro F1 0.8222 | Validation-calibrated threshold |
| DenseNet land-use classifier | 76.90% custom / 86.90% pretrained | Different training budgets |
| Fashion classifier | 41.84% validation accuracy | Five epochs, lightweight architecture |
| Fashion retrieval | Single-query precision@5 = 0.2 | No aggregate retrieval metric |
| Saliency / Grad-CAM | Concepts and notebook workflow reviewed | No saved outputs |
| Stable Diffusion | 40-step latent trajectory; seeded reset figures identical | Saved notebook outputs; no timing benchmark |
| Pixel-space DDPM | 100-step bedroom denoising comparison | Saved five-stage, two-view figure |
| Fruit inspection | Four graded functions pass local tests | Provided ResNet-50; no final grader score or accuracy benchmark supplied |
| Synthetic fruit | Saved worm-damaged mango image, seed 42, 50 steps | Inference only; no augmentation study |
| Manual attention toy model | Train loss 2.3780 → 0.5258 | Two windows; memorization demonstration |
| Shakespeare next-token attention | Train loss 5.6564 → 3.6843 | Five epochs; no held-out evaluation |
| IMDB transformer encoder comparison | Custom and built-in model definitions reviewed | Uploaded notebook unexecuted; no verified metrics |
| Causal Shakespeare decoder | Training loss 4.4761 → 3.2798 | 6.24M parameters; five epochs; validation metrics unavailable |
| English–German translation | 12,075,464 parameters; all three local tests passed; epoch 1 train/val loss 2.412/1.589 | 150,000 prepared pairs; final training and translation quality unavailable |
| CIFAR-10 / MLflow | 79.39% best validation accuracy | 10 epochs; standard test split used for validation/selection; final run lookup uses incorrect ID |
| ResNet-18 fruit/vegetable quality | 80.36% validation accuracy; ONNX and TensorFlow inference grids identical (9/9) | 1 epoch; 5,600 images, 28 classes; full numerical parity and latency untested |
| ResNet-18 global pruning | 91.25% → 91.52% accuracy across baseline/pruned runs; 5,583,456 zero parameters; both files 42.77 MB | Two epochs each; separate runs, no latency benchmark |
| CIFAR-10 dynamic/static PTQ | 15.97 MB baseline → 8.45/4.07 MB; 2.70 ms → 2.42/1.40 ms | Static calibration used 50 test batches; comparative accuracy absent |
| CIFAR-10 QAT | 4.00 MB, 1.36 ms, 86.58% test accuracy | Five-epoch completed fine-tuning; no FP32/PTQ accuracy comparison |
| BLIP VQA dynamic INT8 | 1,467.72 → 508.19 MB; 1.0653 → 0.5352 s on CPU | Same answer on one image/question; no aggregate quality assessment |
| Smart Fleet pruning | 50% sparsity; 99.15% test accuracy retained; 0.86× speedup | Local unit test passed; no physical channel removal |
| Smart Fleet dynamic INT8 | 99.15% test accuracy; 882.00 → 910.04 ms per batch | Only final linear layer quantized; CPU benchmark |
| Smart Fleet fusion | 3 ConvReLU2d, 1 LinearReLU; max difference 1.11759e-08 | Toy verification model; output shape unchanged |
| Smart Fleet QAT | 42.72 → 10.79 MB; 791.0 → 240.9 ms; 100% development accuracy | One epoch; test accuracy formatting ambiguous; final grade unverified |

## Engineering lessons

## 1. Data quality is part of model quality

The data pipeline is not merely preparation for modeling. Its labels, transforms, class balance, sampling, split logic and leakage controls determine what the network can learn and what the resulting metrics mean. Every model should have an explicit input contract and a documented evaluation split.

## 2. Establish meaningful baselines

A simple MLP, linear classifier, smaller CNN or frozen pretrained backbone can provide a useful benchmark before introducing complexity. An advanced architecture is justified when it produces stronger results or better efficiency given the actual constraints.

## 3. Separate model architecture from engineering infrastructure

Reusable layers, backbones, heads, data pipelines, configuration and trainer code are easier to inspect and extend when kept logically separate. This enables the same backbone to support classification or retrieval, and the same DataModule to feed different experiments.

## 4. Generalization and optimization are different

Falling training loss indicates progress on the objective, not guaranteed improvements on unseen examples. The dispatcher experiment even showed lower validation loss alongside worse final validation F1. Metrics should reflect the intended decision.

## 5. Efficiency is empirical

The best DataLoader worker count, batch size, precision or accumulation schedule depends on the system and dataset. Measure throughput, memory and validation quality together. Compare equivalent work, control variables, warm up the hardware and repeat measurements where possible.

## 6. Failure is useful evidence

Chance-level verification accuracy, modest fashion classification, inconsistent validation results and a grader-interface issue all reveal different weaknesses. These are opportunities to diagnose data, loss functions, representation geometry, configuration and function contracts instead of simply increasing the number of epochs.

## 7. Interpretability is not validation

Saliency and Grad-CAM show different aspects of a model's behavior, but they do not certify its predictions. Evaluation against independent data, analysis of systematic errors and domain-specific review remain necessary.

## 8. Reproducibility requires more than a seed

A strong experiment record includes dataset identifiers and licences, split definitions, transformations, software versions, model configuration, random seeds, hardware, timing procedures, checkpoint selection and metrics. Notebook outputs without this information are useful learning evidence but incomplete reproducibility artifacts.

## 9. Treat model artifacts as versioned release inputs

A deployable model is more than learned weights. Preserve the preprocessing contract, configuration, graph or code version, artifact integrity, dependency environment and independent validation. Track training runs separately from deployment approvals and test numerical agreement across inference runtimes. A successful model export does not establish production readiness.

## Portfolio roadmap

This repository-style journal can be an interim milestone for a broader transition toward data engineering, automation and applied AI systems. The following structure is a proposal for a future public repository using independently written code and appropriately licensed data and assets. These files are not included with this journal.

```text
pytorch-learning-portfolio/
├── README.md
├── pyproject.toml
├── configs/
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   └── interpretability/
├── experiments/
├── results/
├── tests/
├── notebooks/
└── docs/
```

Potential independent follow-up work:

- Build a reusable training framework with configuration-driven experiments and reproducible splits.
- Compare a lightweight CNN, residual network and pretrained architecture under a controlled memory and accuracy budget.
- Develop image retrieval with independent gallery/query splits and metrics such as Recall@K, Precision@K and mean average precision.
- Investigate embedding collapse through distance histograms, variance measurements and hard-negative sampling.
- Create an intent-routing model for a new independently sourced dataset, with confusion matrices, macro F1 and confidence-based abstention.
- Extend the course compression benchmarks with a controlled FP32/PTQ/QAT comparison on independent evaluation data, measuring peak memory, latency distributions and predictive quality.
- Add a small interactive inference demonstration using independently implemented models and permitted assets.

Portfolio quality should be judged by the ability to explain and reproduce the work, including what did not work, not the number of architectures or certificates listed.

---

Course-based learning record. See the [source and reproducibility notes](README.md#attribution-and-reproducibility) for scope and limitations.
