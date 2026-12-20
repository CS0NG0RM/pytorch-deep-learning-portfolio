# Model compression and quantization

I learned to distinguish theoretical sparsity and precision reductions from empirically measured storage, latency and predictive quality.

[Back to portfolio overview](README.md)

### Model compression - pruning

The next step after portability is efficiency. A model may classify accurately on a GPU in a notebook and still be unsuitable for deployment if its storage, activation memory, inference latency or power requirements exceed the target device's constraints. Pruning aims to remove unnecessary connections or computational units with acceptable quality loss.

#### Unstructured pruning: removing individual connections

Magnitude-based unstructured pruning ranks individual weights by absolute value and zeros a chosen fraction. Random pruning provides a useful baseline against a magnitude-based criterion.

Given a trained weight tensor $W$ and a binary mask $M$, the effective weights are:

$$
W_{\mathrm{effective}}=W\odot M, \qquad M_i \in \{0,1\}.
$$

The symbol $\odot$ denotes element-wise multiplication, not matrix multiplication. A zero in the mask disables the associated connection. The tensor shape and layer topology are unchanged.

Sparsity measures the fraction of weights that are zero:

$$
s=\frac{\#\{i: w_i=0\}}{N},\qquad N_{\rm nonzero}=N(1-s).
$$

For one million initially nonzero FP32 weights, 30% pruning leaves approximately 700,000 nonzero weights and 300,000 zeros. The original dense tensor occupies 4,000,000 bytes (4 MB or about 3.8 MiB); its dense masked equivalent still occupies the same weight storage, excluding mask overhead. A sparse representation can avoid storing some zero values, but indices and metadata add overhead.

```python
import torch.nn.utils.prune as prune

prune.l1_unstructured(model.fc1, name="weight", amount=0.3)
```

In this course API, a fractional amount requests a proportion of eligible weights and an integer requests a count. Pruning biases is possible but may be unnecessarily disruptive; whether it is appropriate depends on the architecture and objective.

#### Structured pruning: removing entire groups

Structured pruning works at group level: output neurons in a linear layer, convolution filters, or other dependent channel groups. This makes the intended computation more regular and easier to accelerate using dense operators, **provided that the model is physically reconstructed**.

| Weight tensor | Dimension 0 | Dimension 1 |
|---|---|---|
| Linear: [out_features, in_features] | Output neurons | Input features |
| Conv2d: [out_channels, in_channels/groups, kH, kW] | Output filters | Input dimension within groups |

For a vector of weights $w$, two possible importance criteria are:

$$
\lVert w\rVert_1=\sum_i |w_i|,
\qquad
\lVert w\rVert_2=\sqrt{\sum_i w_i^2}.
$$

| Example weight group | L1 norm | L2 norm |
|---|---:|---:|
| [0.1, 0.1, 0.1] | 0.30 | 0.17 |
| [0.25, 0, 0] | 0.25 | 0.25 |

L1 would rank the second group as less important, whereas L2 would rank the first group as less important. The L2 norm gives relatively more influence to larger individual coefficients. This matters because an importance criterion is not a direct measurement of how much a neuron contributes to final accuracy: rescaling, nonlinearities and downstream interactions can change that interpretation.

```python
prune.ln_structured(
    model.fc1, name="weight", amount=0.5, n=2, dim=0
)
```

For a physically reconstructed linear layer with 128 inputs and 64 outputs, the original weight count is 128 x 64 = 8,192. Removing 32 outputs would leave 128 x 32 = 4,096 weights and half the multiply-accumulates in that layer, ignoring bias. If the next linear layer consumed all 64 outputs and produced 10 logits, its input dimension would also need to change to 32. Its weight count drops from 640 to 320. This simple example shows why structured pruning is an architecture and dependency problem rather than just a tensor-masking operation. Residual branches, batch normalization, grouped convolutions and concatenated features complicate the same principle.

For a standard convolution with output height H and width W, the nominal multiply-accumulate count is H x W x C_out x C_in x kH x kW (divide the input-channel term by the number of groups for grouped convolution). Removing complete output channels can therefore reduce both computations and downstream activation dimensions; setting scattered weights to zero does not change this dense operation count.

#### The important PyTorch distinction: masks are not physical removal

The lab's pruning interface creates a reparameterization with the original weights (weight_orig), a binary mask (weight_mask) and effective masked weights. The original model dimensions remain unchanged. Calling prune.remove(layer, "weight") makes the mask's effect permanent by removing the pruning reparameterization, but still does not physically shrink the tensor.

This distinction explains why a model with high measured sparsity can use approximately the same dense storage and inference time, or even incur extra mask overhead. Actual speed and size benefits require suitable sparse storage/kernels or a smaller, consistently reconstructed architecture. Hardware support and sparsity pattern matter; there is no universal sparsity percentage at which a model becomes faster. The approximately 95% figure discussed in the lecture is an example of a benchmark-dependent threshold, not a rule.

Global magnitude pruning works on a collection of layers rather than pruning the same fraction in every layer:

```python
from torch import nn

parameters = [
    (module, "weight") for module in model.modules()
    if isinstance(module, (nn.Conv2d, nn.Linear))
]
prune.global_unstructured(
    parameters, pruning_method=prune.L1Unstructured, amount=0.5
)
for module, name in parameters:
    prune.remove(module, name)
```

The example demonstrates global pruning followed by finalization. Removing the reparameterization stores the zero-valued weights directly; it does not shrink the layers.

#### A practical evaluation approach

1. Establish an unpruned baseline on fixed evaluation data, recording quality, latency, throughput, memory and artifact size.
2. Select eligible layers and prune gradually or at a controlled set of sparsity levels.
3. Fine-tune between pruning stages where appropriate and monitor performance recovery.
4. Remove mask reparameterizations or physically reconstruct the model as required by the intended execution strategy.
5. Benchmark the resulting inference artifact on the same target hardware, inputs and runtime as the baseline.

Useful comparison metrics include accuracy change in percentage points, size ratio, and a latency speedup defined as baseline latency divided by optimized latency. For example, 40 ms -> 25 ms would imply a 1.6x speedup and 38% lower latency; these numbers are hypothetical, not measured lab results.

The key lesson for me is that model compression is ultimately an engineering trade-off. A high sparsity figure is not itself a deployment achievement. The appropriate target is an independently measured improvement in resource use while maintaining acceptable predictive quality. The following completed experiment illustrates precisely why sparsity and actual artifact size must be reported separately.

#### Practical lab - from toy pruning to ResNet-18 fine-tuning

I applied local, structured and global pruning to a small CNN, then explored global unstructured pruning on pretrained ResNet-18. Global pruning uses a shared magnitude threshold across eligible weights rather than forcing each layer to have the same sparsity. For layers with weight counts $N_i$ and sparsity $s_i$, aggregate sparsity is:

$$
s_{\mathrm{global}}=\frac{\sum_i N_i s_i}{\sum_i N_i}.
$$

Masking around half of the targeted ResNet weights left the serialized dense model about the same size, roughly 43 MB. That made the difference between masking and actually removing parameters particularly clear.

### Quantization - changing numerical representation

Pruning reduces the number of active connections; quantization reduces the precision needed to represent weights and, depending on the scheme, activations. One million FP32 weights occupy 4 MB of raw numerical storage. One million INT8 weights occupy 1 MB, ignoring scales, zero points, higher-precision biases, packing and other artifact overhead.

$$
M_{\rm bytes}=\frac{N b}{8}.
$$

Here N is the number of represented values and b is the bits per value. For the 12,075,464-parameter English-German model discussed earlier, FP32 parameter storage is approximately 48 MB and ideal all-INT8 storage is 12 MB, a 75% theoretical reduction. This is a calculation, not an actual quantized Transformer experiment; unsupported modules, scale metadata, buffers and packing mean real artifact sizes may differ.

#### Quantization mathematics: scale, zero point and rounding

The lecture illustrates symmetric signed INT8 quantization. The representable integer range of INT8 is -128 to 127; the symmetric example uses -127 to 127 around zero and computes scale from the maximum absolute weight:

$$
s=\frac{\max_i |w_i|}{127},\qquad
q=\operatorname{clip}\left(\operatorname{round}(w/s),-127,127\right),\qquad
\hat w=sq.
$$

For example, if the largest absolute weight is 1.27, the scale is 0.01. A weight of 0.354 maps to 35 and reconstructs to 0.35, giving an absolute error of 0.004. Without clipping, rounding to the nearest integer introduces at most half a quantization step of error. This explains why outliers, which increase the scale, can reduce precision for the rest of the distribution.

A more general affine quantizer introduces the integer zero point z:

$$
q=\operatorname{clip}(\operatorname{round}(x/s)+z,q_{\min},q_{\max}),\qquad
\hat x=s(q-z).
$$

For an asymmetric observed range, the scale can be obtained from (x_max - x_min) / (q_max - q_min), with a rounded and clipped zero point that maps real zero into the integer domain. Practical observers may adjust ranges, preserve zero coverage and handle degenerate constant tensors. Quantization parameters can be per-tensor, per-channel, or per group; different granularities trade off metadata and kernel complexity against approximation error. Symmetric weights and asymmetric activations are common possibilities, not mandatory choices.

For a quantized dot product, subtracting the zero points from the quantized activations and weights yields an integer accumulation, usually in a wider type such as INT32:

$$
y\approx s_x s_w\sum_i(q_{x,i}-z_x)(q_{w,i}-z_w)+b.
$$

The result can then be rescaled to the next layer's representation. Bias is often retained at higher precision or represented in a wider integer accumulator domain. In other words, INT8 inference does not mean every intermediate is stored as eight bits, and mixed operator support can introduce floating-point boundaries.

#### Static post-training quantization (PTQ)

Weights are fixed after training, so their quantization parameters can be estimated immediately. Activation ranges are input-dependent. Static PTQ estimates those ranges using representative calibration data before deployment and then uses fixed quantization parameters during inference.

The course-style eager workflow is to recreate the compatible model with QuantStub and DeQuantStub boundaries, load the pretrained weights, put it into evaluation mode, fuse compatible operators if necessary, select a suitable quantization configuration, prepare the model (inserting observers), forward representative examples without updating weights, and convert the model.

```python
import torch.ao.quantization as quant

model.cpu().eval()
model.qconfig = quant.get_default_qconfig("fbgemm")
prepared = quant.prepare(model, inplace=False)

with torch.no_grad():
    for images, _ in calibration_loader:
        prepared(images.cpu())

quantized = quant.convert(prepared, inplace=False)
```

This illustrative code assumes the model implements quantization boundaries, fusion and compatible modules, and the selected CPU backend is supported. It follows the API demonstrated in the lesson rather than asserting the latest recommended API.

Calibration is not model training. Observers track characteristics of activation distributions, such as min/max or histograms, to estimate useful scales and zero points. Calibration inputs must be representative of deployment data but separate from an independent held-out test set. Outliers, distribution shifts and clipping can degrade accuracy; static scales are fixed unless the model is recalibrated.

#### Dynamic post-training quantization

Dynamic quantization simplifies deployment of supported linear-heavy models by prequantizing weights and determining activation quantization parameters on the fly within supported operations. Activations between dynamically quantized layers commonly remain floating point. There is no separate calibration pass.

```python
import torch
from torch import nn
import torch.ao.quantization as quant

quantized = quant.quantize_dynamic(
    model.cpu().eval(), {nn.Linear}, dtype=torch.qint8
)
```

The classic CPU workflow in the lecture is particularly applicable to supported linear and recurrent layers. It does not dynamically convert ordinary Conv2d layers in this route. Although this workflow targets CPU backends, quantized inference in general is not limited to CPU; other hardware and runtime-specific quantization implementations support accelerators. Operator support, quantization granularity and kernel implementation decide actual performance.

### Quantization-aware training (QAT)

PTQ introduces rounding at deployment after optimizing a full-precision network. If the resulting perturbation causes unacceptable prediction degradation, QAT trains with simulated low-precision effects so that the model can adapt before final conversion.

Fake quantization is the important mechanism. It applies the quantization-dequantization transformation in the forward pass but represents the result as floating point:

$$
\operatorname{FQ}(x)=s\left[\operatorname{clip}
(\operatorname{round}(x/s)+z,q_{\min},q_{\max})-z\right].
$$

For the actual lecture example with zero point 0, input 0.125 and scale 0.041, round(0.125 / 0.041) = 3. Multiplying back by the scale returns 0.123, an absolute error of 0.002 or 2% relative to the original. The model sees these rounded, floating-point values during training. This is not a measurement of final network accuracy and does not mean the model's performance decreases by the same percentage.

Observers estimate activation and weight ranges; master parameters remain in floating point so small optimizer updates can accumulate. Fake-quantized versions are used in forward computations, and the outputs may be fake-quantized before the next operation. Observers can be frozen later in training to stabilize quantization parameters.

A subtle mathematical issue is that round has zero derivative almost everywhere, so exact differentiation of rounding would block learning. A common straight-through estimator (STE) approximates the gradient of the fake-quantization operation as 1 within the representable range and may suppress it for clipped inputs. This is a surrogate gradient, not the exact derivative of rounding. It is the mechanism allowing the optimizer to update floating-point master weights despite the discrete forward constraint.

#### Layer fusion and batch-normalization folding

Separate convolution, batch normalization and ReLU layers may introduce intermediate fake-quantization boundaries that differ from the final deployed kernel. Fusion aligns the simulated graph with supported quantized operators.

For an affine convolution result Wx + b and inference-time batch-normalization parameters (mean $\mu$, variance $\sigma^2$, learnable $\gamma$ and $\beta$), the normalized result is:

$$
y=\gamma\frac{Wx+b-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta.
$$

With fixed inference running statistics, the normalization can be folded into new weights and biases (per output channel):

$$
W'=\frac{\gamma}{\sqrt{\sigma^2+\epsilon}}W,\qquad
b'=\frac{\gamma(b-\mu)}{\sqrt{\sigma^2+\epsilon}}+\beta.
$$

For one output channel with W = 2, b = 0.5, $\mu$ = 1, variance = 4, $\gamma$ = 3 and $\beta$ = 0.2 (ignoring epsilon for illustration), W' = 3 and b' = -0.55. For x = 2, the original convolution plus batch normalization gives 5.45, as does 3 x 2 - 0.55. ReLU remains a nonlinear operation but may be fused in the same execution kernel. This folding explains why fusion is more than merely grouping code; appropriate training-aware fusion must preserve batch-normalization training behavior until conversion or freezing.

#### QAT workflow and trade-offs

Starting with pretrained weights, define quantization boundaries and use appropriate QAT-aware fusion. Assign a compatible QAT configuration, put the model in training mode, prepare it for QAT, and create the optimizer for the prepared model. Fine-tune with the normal training objective; evaluate the fake-quantized behavior; then switch to evaluation mode, convert on the appropriate backend and benchmark the converted artifact.

```python
import torch.ao.quantization as quant

model.train()
model.qconfig = quant.get_default_qat_qconfig("fbgemm")
qat_model = quant.prepare_qat(model, inplace=False)

optimizer = torch.optim.Adam(qat_model.parameters(), lr=1e-4)
# Fine-tune using the normal training loop on the chosen device.

qat_model.cpu().eval()
int8_model = quant.convert(qat_model, inplace=False)
```

The code is illustrative and assumes any required QAT-specific fusion has already been done. Actual observer-freezing schedules, device support and conversion requirements depend on the implementation.

| Characteristic | Dynamic PTQ | Static PTQ | QAT |
|---|---|---|---|
| Extra training | No | No | Yes |
| Activation parameters | Runtime for supported ops | Fixed from calibration | Estimated during simulated quantization, fixed for converted static model |
| Typical scope in course | Supported linear/recurrent operators | Supported CNN/linear operators | Supported quantized operators where PTQ quality is insufficient |
| Preparation effort | Lower | Moderate | Higher |
| Quality and speed | Must measure | Must measure | May recover quality; converted runtime still needs benchmarking |

The engineering takeaway is not simply to use the lowest possible bit width. Model deployment is a constrained optimization problem: minimize inference latency, storage, bandwidth and energy while meeting a task-specific quality threshold and hardware constraints. Pruning and quantization can be complementary, but a sparse dense artifact may still occupy full storage and quantization does not automatically exploit its zeros. Comparing FP32, PTQ and QAT models using identical validation data, test hardware, warm-up, batch size, execution providers and metrics is more useful than assuming a fixed speedup.

#### Practical lab - quantizing a CIFAR-10 CNN and a vision-language model

I compared dynamic quantization, static quantization and QAT on a pretrained CIFAR-10 CNN. Dynamic quantization affected supported linear layers, while static quantization and the converted QAT model also covered convolutional layers.

The FP32 model was about 16 MB. Dynamic quantization brought it down to roughly 8 MB, while static quantization and QAT reduced it to around 4 MB. The latter two methods also nearly halved the measured inference latency. This illustrates both the theoretical storage ratio between FP32 and INT8 and the importance of which operators are covered.

The QAT experiment used a short fine-tuning run and converted the network to an INT8 model. Its recorded test accuracy was around 87%; equivalent accuracy measurements for the other methods were not available, so quality retention cannot be directly compared.

#### Dynamic quantization of BLIP for visual question answering

I applied dynamic quantization to supported linear layers in a pretrained BLIP model on CPU. The model size went from about 1.5 GB to 0.5 GB, and the measured inference time was roughly halved. Both models gave the same answer to the example image and question. A wider evaluation would be needed to establish whether answer quality is retained.

This experiment made the difference between CNNs and linear-heavy architectures more tangible. The best quantization approach depends on the operations that dominate the workload, the target hardware and the required predictive quality.

---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
