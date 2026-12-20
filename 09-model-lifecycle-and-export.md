# Model lifecycle, experiment tracking and interoperability

[Back to portfolio overview](README.md)

## Saving and restoring models

The deployment module covered the distinction between preserving a model for further training and exporting it for inference in another runtime.

Saving a state dictionary preserves learned parameters and persistent buffers, without tying the artifact to the entire serialized Python object.

```python
torch.save(model.state_dict(), "weights.pt")

restored = build_model(config)
state = torch.load("weights.pt", map_location="cpu", weights_only=True)
restored.load_state_dict(state)
restored.eval()
```

I also learned why training checkpoints need more than model weights. Optimizer state, epoch and loss allow training progress to be resumed; scheduler state, random state and mixed-precision scaler state matter when those components are used.

```python
torch.save({
    "epoch": epoch,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "loss": float(epoch_loss),
}, "checkpoint.pt")
```

Unrestricted pickle deserialization can execute code when loading an untrusted artifact. I prefer state dictionaries and restricted weight loading to reduce that risk.

## Experiment tracking with MLflow

I worked with a LightningModule, a CIFAR-10 DataModule and an MLflow callback that logged the architecture, hyperparameters, validation metrics and checkpoints throughout training.

| Run configuration | Value |
|---|---|
| Dataset | CIFAR-10 |
| Epochs | 10 |
| Batch size | 128 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Scheduler | ReduceLROnPlateau |
| Best validation accuracy | 79.4% |

A practical lesson was that the final model state is not necessarily the best checkpoint. I noticed that the course workflow logged the last model even though it also saved the best one. Also, the standard CIFAR-10 test split was used for validation, so I treat the recorded score as a validation result.

This is the general tracking pattern I learned:

```python
import mlflow

with mlflow.start_run():
    mlflow.log_params({"lr": 0.001, "batch_size": 128})
    for epoch, metrics in enumerate(training_history):
        mlflow.log_metric("val_accuracy", metrics["val_accuracy"], step=epoch)
    mlflow.log_artifact("weights.pt")
```

## Cross-framework export

In the ONNX lab, I adapted a pretrained ResNet-18 to classify 28 fruit and vegetable quality categories using a dataset of 5,600 images. After one epoch, the validation accuracy was 80.4%.

I exported the trained architecture and weights to ONNX, ran inference with ONNX Runtime, converted the graph to TensorFlow SavedModel and reloaded the converted model. In the saved sample grids, the ONNX and TensorFlow versions agreed on all nine displayed predictions.

The important export choices were specifying a representative input, naming input and output tensors and allowing the batch dimension to vary:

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
        "predictions": {0: "batch"},
    },
)
```

Constant folding precomputes operations with constant inputs. Dynamic axes make selected dimensions variable, subject to the exported graph and runtime.

Comparing output scores is more informative than comparing class labels alone. This is a compact numerical parity check for a CPU model and one representative input:

```python
import numpy as np
import onnxruntime as ort

session = ort.InferenceSession("model.onnx")
name = session.get_inputs()[0].name

with torch.no_grad():
    expected = model(example).cpu().numpy()

actual = session.run(None, {name: example.cpu().numpy()})[0]
np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-5)
```

The lab made the importance of input normalization, class mappings and compatible runtime operators apparent. I would keep those alongside the checkpoint and export configuration when handing a model over to another system.

---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
