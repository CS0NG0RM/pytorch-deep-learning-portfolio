# Model compression and quantization

[Back to portfolio overview](README.md)

## Pruning

In the pruning exercises, I applied magnitude-based unstructured pruning and structured pruning to convolutional and linear layers. Unstructured pruning masks individual weights; structured pruning masks groups such as output filters.

For each pruned weight tensor:

$$
W_{\mathrm{effective}}=W_{\mathrm{original}}\odot M.
$$

PyTorch retains the original weight tensor and multiplies it by a binary mask. Even after removing the pruning reparametrization, the tensor still has its original shape. Sparse kernels or physical removal of channels are needed to exploit sparsity for storage or computation.

```python
from torch.nn.utils import prune

prune.l1_unstructured(model.fc, name="weight", amount=0.3)
prune.remove(model.fc, "weight")
```

The ResNet-18 lab used global pruning across eligible layers. Nearly half of the targeted weights were zeroed, but the model files remained around 43 MB. That made the difference between mathematical sparsity and physical model compression clear.

## Quantization mathematics

A one-million-weight FP32 tensor needs four MB of raw storage; INT8 needs one MB, before metadata and packing.

For symmetric quantization with scale $s$:

$$
s=\frac{\max_i |w_i|}{127},\qquad
q=\operatorname{clip}(\operatorname{round}(w/s),-127,127),
\qquad \hat w=sq.
$$

A maximum absolute weight of 1.27 gives a scale of 0.01. The weight 0.354 rounds to 35 and reconstructs to 0.35. The absolute error is 0.004.

For affine quantization, a zero point $z$ allows values to be represented on an offset integer grid:

$$
q=\operatorname{clip}(\operatorname{round}(x/s)+z,q_{\min},q_{\max}),
\qquad \hat x=s(q-z).
$$

I found the scale and rounding examples particularly useful when learning why a conversion to lower precision can change model predictions.

## Dynamic and static post-training quantization

Dynamic quantization prequantizes supported weights and computes activation quantization parameters at runtime. It does not need calibration. In the classic CPU workflow, I targeted linear layers:

```python
import torch
from torch import nn
import torch.ao.quantization as quant

quantized = quant.quantize_dynamic(
    model.cpu().eval(), {nn.Linear}, dtype=torch.qint8
)
```

Static quantization instead uses observers to estimate activation ranges from representative inputs before conversion:

```python
model.cpu().eval()
model.qconfig = quant.get_default_qconfig("fbgemm")
prepared = quant.prepare(model, inplace=False)

with torch.no_grad():
    for images, _ in calibration_loader:
        prepared(images.cpu())

quantized = quant.convert(prepared, inplace=False)
```

This example assumes quantization boundaries and compatible modules are already in place. Calibration records activation ranges; it does not update the model weights.

## Quantization-aware training (QAT)

QAT exposes the network to rounding effects during fine-tuning by simulating INT8 quantization and immediately converting the values back to floating point.

For the lecture example, input 0.125 and scale 0.041 give a rounded integer of 3, which reconstructs to 0.123. The relative error is 1.6%. Floating-point master weights remain trainable, and a straight-through gradient approximation allows optimization despite the non-differentiable rounding operation.

Layer fusion also plays an important role. For fixed BatchNorm running statistics, a convolution and following normalization can be expressed using equivalent weights and bias:

$$
W'=\frac{\gamma}{\sqrt{\sigma^2+\epsilon}}W,
\qquad
b'=\frac{\gamma(b-\mu)}{\sqrt{\sigma^2+\epsilon}}+\beta.
$$

This is why compatible convolution, normalization and activation sequences can be fused before quantization.

## CIFAR-10 compression experiment

I compared three approaches on a pretrained CNN with four convolutional and three linear layers. Dynamic quantization converted the linear weights, while static and QAT converted the convolutional layers too.

| Model | Size | Mean inference latency |
|---|---:|---:|
| FP32 | 16.0 MB | 2.70 ms |
| Dynamic INT8 | 8.5 MB | 2.42 ms |
| Static INT8 | 4.1 MB | 1.40 ms |
| QAT INT8 | 4.0 MB | 1.36 ms |

The measurements use the course benchmark helper. After five epochs of fine-tuning, the converted QAT model reached 86.6% test accuracy.

The INT8 QAT artifact was approximately 75% smaller and nearly twice as fast as the baseline. Dynamic quantization offered a smaller benefit because the convolutional backbone remained at higher precision.

## BLIP visual question answering

I applied dynamic INT8 quantization to supported linear layers in a pretrained BLIP model on CPU.

| Measurement | FP32 | Dynamic INT8 |
|---|---:|---:|
| Model size | 1.47 GB | 0.51 GB |
| Inference latency | 1.07 s | 0.54 s |
| Answer to the example image/question | eiffel tower | eiffel tower |

The model artifact was roughly 65% smaller and the example inference time nearly halved. This was a useful contrast with selective dynamic quantization of CNNs, where only a small fraction of the network may be affected.

The lesson was to choose compression based on the operations that dominate the architecture, then benchmark the converted model rather than infer the speedup from its bit width.

---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
