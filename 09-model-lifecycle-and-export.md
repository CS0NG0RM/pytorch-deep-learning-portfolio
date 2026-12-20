# Model lifecycle, experiment tracking and interoperability

I focused on how trained models can be versioned, tracked, exported and evaluated beyond the original training environment.

[Documentation index](README.md) · [Portfolio overview](../README.md)

## Preparing models for deployment

This module connects model experimentation to the operational ML lifecycle: persistence, experiment management, interoperability and deployment-oriented optimization.

### Model serialization, checkpoints and version control

A training notebook saves code and recorded outputs, not the live in-memory model by default. Serialization creates a persistent artifact that can be restored without repeating training.

| Persistence method | Contents and purpose |
|---|---|
| Full serialized Python model | Model object tied to class definitions and environment; brittle and riskier for untrusted files |
| State dictionary | Learned parameters and persistent buffers, restored into a compatible architecture |
| Training checkpoint | Model and optimizer state plus training progress and metadata |

A minimal inference-oriented pattern:

```python
torch.save(model.state_dict(), "weights.pt")

restored = build_model(config)
state = torch.load("weights.pt", map_location="cpu", weights_only=True)
restored.load_state_dict(state)
restored.eval()
```

A resumable training checkpoint can preserve the model and optimizer state dictionaries, epoch, validation loss, best metric, scheduler state, random-number-generator state and mixed-precision scaler state where applicable. A seed is not a replacement for full RNG state. Checkpointing supports recovery, rollback, experiment branching and selection of the best-performing model. Model state dictionaries can contain persistent buffers such as running batch-normalization statistics.

Versioning should associate each artifact with an architecture configuration, source code commit, dataset version and split, dependency environment, hyperparameters, evaluation metrics, timestamp and artifact integrity information. Keep training checkpoints distinct from validated inference artifacts. A checkpoint saved at a validation hook may not capture every subsequent training transition, such as a scheduler update.

Security is a first-class concern. Unrestricted pickle-based deserialization can execute code on loading. Restricted weight loading reduces that risk but does not make arbitrary third-party artifacts trustworthy. Verify provenance and integrity, use controlled storage and environments, and apply access control and audit logging.

### MLflow experiment tracking and model lifecycle management

An experiment groups related model-training attempts; a run represents one attempt with its own identity, parameters, metrics, tags and artifacts.

| MLflow concept | Responsibility |
|---|---|
| Experiment | Organizes related runs |
| Run | Records a specific training configuration and execution |
| Parameters | Configuration such as model type, LR and batch size |
| Metrics | Scalar observations, optionally indexed by epoch or step |
| Artifacts | Saved models, checkpoints, data summaries and plots |
| Tags | Searchable metadata |
| Model Registry | Explicit registration and version/lifecycle management |

A tracking server allows runs to be searched and compared, and artifacts to be retrieved. Logging a model artifact does not automatically register, approve or deploy the model. Production workflows may add registry-level controls, independent validation and approval gates.

#### Practical lab — PyTorch Lightning, CIFAR-10 and MLflow

**Source:** executed C3_M4_Lab_1_mlflow notebook.

The lab trains a lightweight CNN on CIFAR-10 and implements a custom logging callback integrated into Lightning's lifecycle. The run is stored in the experiment named CIFAR10_CNN.

```text
LightningDataModule → Lightning Trainer ← LightningModule
       data             orchestration     model and training steps
                              ↓
                 custom lifecycle callback
                              ↓
                   MLflow run + artifacts
```

The DataModule encapsulates data preparation, random training crops and horizontal flips, normalization and loaders. The LightningModule encapsulates the network, cross-entropy objective, training and validation steps, TorchMetrics accuracy, optimizer and scheduler. The Trainer performs optimization and manages lifecycle callbacks.

| CNN stage | Output per image |
|---|---|
| RGB input | 3 × 32 × 32 |
| Conv + ReLU + max pool | 32 × 16 × 16 |
| Conv + ReLU + max pool | 64 × 8 × 8 |
| Conv + ReLU + max pool | 128 × 4 × 4 |
| Flatten | 2,048 |
| Linear + ReLU + dropout | 512 |
| Linear classification head | 10 logits |

| Configuration | Recorded value |
|---|---:|
| Dataset | CIFAR-10 |
| Training / evaluation images | 50,000 / 10,000 (standard splits) |
| Batch size / loader workers | 128 / 2 |
| Epochs | 10 |
| Seed | 42 |
| Optimizer | Adam |
| Initial LR | 0.001 |
| Dropout | 0.25 |
| LR scheduler | ReduceLROnPlateau |
| Scheduler factor / patience | 0.1 / 3 |
| Scheduler monitor | Validation loss |
| **Best recorded validation accuracy** | **79.39%** |

The custom callback uses three lifecycle hooks:

- On training start: log model type, optimizer, starting learning rate, scheduler, batch size and seed.
- On validation epoch end: skip the sanity-check phase; log tracked training/validation losses, current learning rate and validation accuracy; on improvement, serialize model and optimizer state, epoch, loss, accuracy and seed, and upload the checkpoint as a run artifact.
- On training end: log the best accuracy; compute a multiclass confusion matrix in evaluation mode with gradients disabled; save it as an artifact; log the final model with a representative input example.

The notebook records completion of training and successful startup of a background MLflow UI. The Python tracking client lists the completed run ID 42e99296ce074d69bb77649e208ef5fa. A later inspection cell uses a different, nonexistent run ID and therefore fails to retrieve its details. Correcting the ID is sufficient to address that lookup error if the same tracking store is available; no retraining is indicated by the error. The notebook has not been edited or rerun for this journal.

#### Key technical takeaways and limitations

- Separating data, model, trainer and tracking concerns improves maintainability and allows callbacks to be reused across experiments.
- The lab uses the standard CIFAR-10 test split as its validation set, including checkpoint selection. It should not be reported as a final untouched test accuracy. Create a separate validation split for selection and reserve the test split for final evaluation.
- The logged final model and final confusion matrix use the last training state, not necessarily the best validation checkpoint. Restore and evaluate the selected checkpoint before comparing or publishing metrics.
- The manually saved checkpoint omits scheduler and full RNG state; exact continuation is not established.
- The callback attempts to log training loss from Lightning's available callback metrics; the saved notebook does not verify whether those values are epoch aggregates in the tracking backend.
- Suppressing warnings and stderr makes diagnostics and debugging more difficult. In production, preserve structured error and diagnostic logs.
- Local tracking works for the lab. Production infrastructure should manage shared artifact storage, access control, backups, audit trails, model approval and environment reproducibility.

### Exporting models with ONNX — framework interoperability

ONNX (Open Neural Network Exchange) is a standard graph representation of model operators, initializers, tensor specifications and metadata. Export separates the development framework from the runtime: a trained PyTorch network can be exported to an ONNX file and executed by a compatible runtime without reconstructing the original Python class.

| PyTorch state/checkpoint artifact | ONNX inference artifact |
|---|---|
| Preserves model weights and optionally training state | Encodes an executable computational graph plus weights |
| Restoration generally requires compatible model code | Execution requires a compatible ONNX runtime and supported operators |
| Suitable for training continuation with sufficient state | Primarily targets inference portability |
| Environment-dependent | Enables heterogeneous runtime integrations |

The course's example export workflow is:

1. Reconstruct the original model and load its trained state dictionary.
2. Switch to evaluation mode so dropout and batch-normalization behavior are appropriate for inference.
3. Create a representative input with correct shape and dtype.
4. Export the graph with suitable operator set, parameters, I/O names and any supported dynamic dimensions.
5. Create an ONNX Runtime inference session, discover input names and supply preprocessed NumPy arrays.
6. Verify exported predictions and measure performance on the intended hardware.

Representative course-style code (illustrative, not executed at this checkpoint):

```python
model.eval()
example = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model, example, "model.onnx",
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["image"],
    output_names=["predictions"],
    dynamic_axes={
        "image": {0: "batch"},
        "predictions": {0: "batch"}
    }
)
```

Export arguments vary by exporter generation and runtime version. This is the lesson-style interface, not a claim about the latest recommended API. Operator sets specify operator definitions and semantics. Constant folding precomputes eligible constant expressions, whereas dynamic axes allow designated dimensions, such as batch size, to vary. Dynamic input shapes must actually be supported by the model operators and runtime.

```python
import onnxruntime as ort

session = ort.InferenceSession("model.onnx")
name = session.get_inputs()[0].name
with torch.no_grad():
    expected = model(example).cpu().numpy()
actual = session.run(None, {name: example.cpu().numpy()})[0]
np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-5)
```

The example assumes CPU-compatible model/input tensors, NumPy imported as np, and a single tensor output. Real deployment requires matching preprocessing, dtype, device and output semantics. Compare outputs on diverse representative inputs and supported shapes, establish application-specific tolerances, and evaluate task metrics, memory, throughput and latency independently.

The opset version and runtime determine operator compatibility. A successful export is not proof of numerical equivalence, portability to every hardware target, speedup or quality. Deployment also requires dependency management, error handling, monitoring, secure artifact distribution and rollback.

#### Key technical takeaways

- Model persistence and model export solve different problems: restoring training state versus interoperable execution.
- ONNX is a graph format, not a hosting service or a guarantee of inference acceleration.
- Named I/O, shape contracts and consistent preprocessing reduce integration errors.
- Test equivalence across runtimes and compare actual deployment benchmarks rather than assuming smaller graphs always run faster.
- Model governance extends from training provenance to validated inference artifacts and release controls.

#### Practical lab — transferring a fruit quality classifier across frameworks

Source: executed C3_M4_Lab_2_onnx notebook.

This lab made the difference between serialization and deployment tangible. Instead of training another large network from scratch, I used a pretrained ResNet-18 with a new classification head for a small fruit and vegetable quality dataset. The lab freezes the pretrained layers and trains the adapted classifier, then exports the trained model and runs it in two different inference frameworks.

| Data and model configuration | Recorded value |
|---|---:|
| Product types | 14 |
| Classes (healthy/rotten per type) | 28 |
| Images per class | 200 |
| Total images | 5,600 |
| Training / validation images | 4,480 / 1,120 |
| Batch size (derived from loader counts) | 32 |
| Input shape | 3 × 224 × 224 |
| Training device | CUDA |
| Training epochs | 1 |
| Training loss | 2.0298 |
| Validation loss | 0.9677 |
| Validation accuracy | **80.36%** |

The 28 classes are joint product-quality categories: the model predicts, for example, a rotten mango rather than predicting fruit type and quality in two separate heads. The reported accuracy therefore evaluates all 28 joint categories. The dataset count is balanced overall, although balance within each split is not established by the saved summary.

```text
Pretrained ResNet-18 → adapted 28-class head → training
                                                 ↓
                                        fruit_veg_model.onnx
                                           ↙             ↘
                                 ONNX Runtime        ONNX-TF backend
                                      ↓                   ↓
                                  predictions     TensorFlow SavedModel
                                                          ↓
                                                     predictions
```

The recorded export used opset 11 to support the lab's optional TensorFlow conversion, named input/output tensors, constant folding and a dynamic batch dimension. For a batch of B images, the input shape is (B, 3, 224, 224) and the logits have shape (B, 28). Even though tracing used one example image, the runtime processed a batch of nine.

The model was successfully exported, loaded by ONNX Runtime, converted to a TensorFlow representation using the ONNX-TF backend, saved in the native TensorFlow SavedModel format, and reloaded through the serving signature for inference.

| Export and inference check | Recorded outcome |
|---|---|
| PyTorch → ONNX | Export successful |
| ONNX Runtime inference | Successful, 9/9 displayed classifications correct |
| ONNX → TensorFlow SavedModel | Export successful |
| Reload native TensorFlow model | Successful |
| Native TensorFlow inference | Successful, 9/9 displayed classifications correct |
| Saved prediction grids | Byte-for-byte identical between the two runtimes |

The nine displayed predictions were inspected, and the two embedded PNG images were independently compared. They are identical, meaning that the displayed classifications and visualization match exactly. This does **not** establish that the raw logits are identical or that all 1,120 validation predictions match across runtimes. The saved notebook contains no timing benchmark, model-file size comparison or numerical parity test.

One useful numerical validation criterion when porting a model is an element-wise absolute/relative tolerance:

$$
|y_{\rm export}-y_{\rm reference}| \leq \mathrm{atol}+\mathrm{rtol}|y_{\rm reference}|.
$$

For example, if the reference logit is 2.0 and the tolerances are 0.00001 absolute and 0.001 relative, the permitted absolute difference is 0.00201. This is an illustrative test, not a result from the lab. For a classifier, matching class labels is a separate check, since a small change around a decision boundary can change the predicted class.

Why this matters: enterprise applications often use a different inference stack from the training team. A common model representation can reduce dependency on the original Python code, but an exported graph is only one part of a deployment contract. The exact preprocessing, label order, input layout and model version have to travel with it. Runtime operator support, device providers and numerical behavior also need to be evaluated; a successful conversion alone is not a scalability or latency benchmark.

---

Course-based learning record. See the [source and reproducibility notes](README.md#attribution-and-reproducibility) for scope and limitations.
