# Model lifecycle, experiment tracking and interoperability

I focused on how trained models can be versioned, tracked, exported and evaluated beyond the original training environment.

[Back to portfolio overview](README.md)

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

For training continuation, the optimizer state is also needed:

```python
torch.save({
    "epoch": epoch,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "loss": float(epoch_loss),
}, "checkpoint.pt")
```

This is the basic checkpoint structure from the course. Additional state, such as a scheduler or scaler, should be saved when used.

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

A minimal tracking pattern records a training configuration and validation score against one run:

```python
import mlflow

mlflow.set_experiment("image-classification")
with mlflow.start_run():
    mlflow.log_params({"architecture": "ResNet18", "lr": 1e-3})
    for epoch, metrics in enumerate(training_history):
        mlflow.log_metric("val_accuracy", metrics["val_accuracy"], step=epoch)
    mlflow.log_artifact("weights.pt")
```

The example assumes an existing training history and saved model file. The actual lab integrated tracking through Lightning callbacks, rather than reconstructing the metrics manually.

#### Practical lab - PyTorch Lightning, CIFAR-10 and MLflow

I used a LightningModule for training and validation, a DataModule for CIFAR-10 and a callback for MLflow logging. The callback recorded configuration, loss, accuracy and checkpoints. Separating the model, trainer and tracking concerns made it easier to reuse the workflow.

For production experiments I would keep validation and test splits separate, track the selected checkpoint rather than only the last model and preserve optimizer, scheduler and random states when exact resumption matters.

#### Key technical takeaways and limitations

- Separating data, model, trainer and tracking concerns improves maintainability and allows callbacks to be reused across experiments.
- The lab uses the standard CIFAR-10 test split as its validation set, including checkpoint selection. It should not be reported as a final untouched test accuracy. Create a separate validation split for selection and reserve the test split for final evaluation.
- The logged final model and final confusion matrix use the last training state, not necessarily the best validation checkpoint. Restore and evaluate the selected checkpoint before comparing or publishing metrics.
- The manually saved checkpoint omits scheduler and full RNG state; exact continuation is not established.
- The callback attempts to log training loss from Lightning's available callback metrics; the saved notebook does not verify whether those values are epoch aggregates in the tracking backend.
- Suppressing warnings and stderr makes diagnostics and debugging more difficult. In production, preserve structured error and diagnostic logs.
- Local tracking works for the lab. Production infrastructure should manage shared artifact storage, access control, backups, audit trails, model approval and environment reproducibility.

### Exporting models with ONNX - framework interoperability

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

Illustrative export code:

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

#### Practical lab - transferring a fruit quality classifier across frameworks

I adapted a pretrained ResNet-18 to classify 28 fruit and vegetable quality categories. The classification head was trained while pretrained layers were frozen. I exported the model to ONNX, ran inference with ONNX Runtime, converted it to TensorFlow SavedModel and reloaded it in TensorFlow. The displayed predictions agreed on the sample images. This demonstrates interoperability, not equivalence on all inputs.

An exported model must retain its preprocessing, label order, input shape and output semantics. To check numerical parity, I would compare outputs using absolute and relative tolerances:

$$
|y_{\mathrm{export}}-y_{\mathrm{reference}}|\leq \mathrm{atol}+\mathrm{rtol}|y_{\mathrm{reference}}|.
$$

Matching class labels is a separate check, particularly near a decision boundary.

---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
