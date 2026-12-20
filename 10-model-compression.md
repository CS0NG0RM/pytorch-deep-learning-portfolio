# Model compression and quantization

I learned to distinguish theoretical sparsity and precision reductions from empirically measured storage, latency and predictive quality.

[Documentation index](README.md) · [Portfolio overview](../README.md)

### Model compression — pruning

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

For one million initially nonzero FP32 weights, 30% pruning leaves approximately 700,000 nonzero weights and 300,000 zeros. The original dense tensor occupies 4,000,000 bytes (4 MB or about 3.81 MiB); its dense masked equivalent still occupies the same weight storage, excluding mask overhead. A sparse representation can avoid storing some zero values, but indices and metadata add overhead.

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
| [0.1, 0.1, 0.1] | 0.30 | 0.1732 |
| [0.25, 0, 0] | 0.25 | 0.2500 |

L1 would rank the second group as less important, whereas L2 would rank the first group as less important. The L2 norm gives relatively more influence to larger individual coefficients. This matters because an importance criterion is not a direct measurement of how much a neuron contributes to final accuracy: rescaling, nonlinearities and downstream interactions can change that interpretation.

```python
prune.ln_structured(
    model.fc1, name="weight", amount=0.5, n=2, dim=0
)
```

For a physically reconstructed linear layer with 128 inputs and 64 outputs, the original weight count is 128 × 64 = 8,192. Removing 32 outputs would leave 128 × 32 = 4,096 weights and half the multiply-accumulates in that layer, ignoring bias. If the next linear layer consumed all 64 outputs and produced 10 logits, its input dimension would also need to change to 32. Its weight count drops from 640 to 320. This simple example shows why structured pruning is an architecture and dependency problem rather than just a tensor-masking operation. Residual branches, batch normalization, grouped convolutions and concatenated features complicate the same principle.

For a standard convolution with output height H and width W, the nominal multiply-accumulate count is H × W × C_out × C_in × kH × kW (divide the input-channel term by the number of groups for grouped convolution). Removing complete output channels can therefore reduce both computations and downstream activation dimensions; setting scattered weights to zero does not change this dense operation count.

#### The important PyTorch distinction: masks are not physical removal

The lab's pruning interface creates a reparameterization with the original weights (weight_orig), a binary mask (weight_mask) and effective masked weights. The original model dimensions remain unchanged. Calling prune.remove(layer, "weight") makes the mask's effect permanent by removing the pruning reparameterization, but still does not physically shrink the tensor.

This distinction explains why a model with high measured sparsity can use approximately the same dense storage and inference time, or even incur extra mask overhead. Actual speed and size benefits require suitable sparse storage/kernels or a smaller, consistently reconstructed architecture. Hardware support and sparsity pattern matter; there is no universal sparsity percentage at which a model becomes faster. The approximately 95% figure discussed in the lecture is an example of a benchmark-dependent threshold, not a rule.

#### A practical evaluation approach

1. Establish an unpruned baseline on fixed evaluation data, recording quality, latency, throughput, memory and artifact size.
2. Select eligible layers and prune gradually or at a controlled set of sparsity levels.
3. Fine-tune between pruning stages where appropriate and monitor performance recovery.
4. Remove mask reparameterizations or physically reconstruct the model as required by the intended execution strategy.
5. Benchmark the resulting inference artifact on the same target hardware, inputs and runtime as the baseline.

Useful comparison metrics include accuracy change in percentage points, size ratio, and a latency speedup defined as baseline latency divided by optimized latency. For example, 40 ms → 25 ms would imply a 1.6× speedup and 37.5% lower latency; these numbers are hypothetical, not measured lab results.

The key lesson for me is that model compression is ultimately an engineering trade-off. A high sparsity figure is not itself a deployment achievement. The appropriate target is an independently measured improvement in resource use while maintaining acceptable predictive quality. The following completed experiment illustrates precisely why sparsity and actual artifact size must be reported separately.

#### Practical lab — from toy pruning to ResNet-18 fine-tuning

Source: completed C3_M4_Lab_3_pruning (1) notebook. This is the completed execution, superseding the earlier snapshot that stopped during the pruned model's second epoch.

The first part of the lab uses a deliberately small, untrained model to inspect what PyTorch actually changes. An RGB input of 6 × 6 passes through a 3 × 3 convolution with 16 filters, ReLU, flattening and a linear layer mapping 256 features to 10 outputs. The convolution has 16 × 3 × 3 × 3 = 432 weights and the linear layer has 256 × 10 = 2,560 weights, excluding biases.

| Pruning demonstration | Recorded result |
|---|---|
| Local L1 unstructured pruning, 30% convolution weights | 130 of 432 weights masked; 30.09% sparsity |
| L2 structured pruning, 50% linear output rows | 5 out of 10 rows of weights zeroed; 1,280 of 2,560 weights |
| Global L1 pruning, 20% across both layers | Convolution: 8.33%; linear: 21.95%; aggregate approximately 19.99% |

Global sparsity is weighted by the number of eligible weights, not the unweighted average of each layer's percentage:

$$
s_{\rm global}=\frac{\sum_i N_i s_i}{\sum_i N_i}.
$$

In the two-layer example, the observed proportions correspond to 36 zero convolution weights and 562 zero linear weights, giving 598 / 2,992 = 19.9866%. Global magnitude pruning therefore selects a shared threshold across specified weight tensors rather than requiring identical layer sparsity. This also raises a sensitivity issue: layers with different weight scales may be affected disproportionately.

The notebook confirms that pruning temporarily registers weight_orig as a parameter and weight_mask as a buffer. After prune.remove, the ordinary weight parameter is restored with the zeros embedded and the mask buffer removed. The structured demonstration retains all ten outputs; the five zeroed weight rows do not necessarily produce zero outputs because the biases were not pruned.

The second part of the lab applies global unstructured pruning to pretrained ResNet-18 using the same fruit and vegetable dataset family as the ONNX lab: 5,600 images, 28 classes, 4,480 training images and 1,120 validation images. Both comparison models use the same DataLoaders and two configured training epochs on CUDA. The unpruned model is trained as the baseline; the comparison model has 50% global L1 pruning applied to eligible convolution/linear weights before fine-tuning, excluding the final classifier. Masks remain active during fine-tuning and are removed after the training run.

| Training run | Epoch | Train loss | Validation loss | Validation accuracy |
|---|---:|---:|---:|---:|
| Unpruned | 1 | 1.3204 | 0.3578 | 90.54% |
| Unpruned | 2 | 0.4915 | 0.2751 | 91.25% |
| Pruned | 1 | 1.7463 | 0.5738 | 86.07% |
| Pruned | 2 | 0.6688 | 0.3187 | 91.52% |

| Final comparison | Unpruned | Pruned |
|---|---:|---:|
| Total parameter elements | 11,200,496 | 11,200,496 |
| Nonzero parameter elements | 11,200,496 | 5,617,040 |
| Saved model size (reported) | 42.77 MB | 42.77 MB |
| Validation accuracy | 91.25% | 91.52% |
| Macro precision | 0.9197 | 0.9239 |
| Macro recall | 0.9166 | 0.9196 |
| Macro F1 | 0.9137 | 0.9189 |

The weighted-layer analysis reported 11,186,048 elements, of which 5,583,456 were zero (49.91%), both immediately after pruning and after fine-tuning and removing the masks. The full parameter count includes additional parameters such as biases, which explains the different denominator in the comparison report. Across all parameters, approximately 49.85% are zero.

The pruned model's final accuracy was 0.27 percentage points higher and macro F1 was 0.0052 higher than the unpruned baseline. The first-epoch accuracy gap of 4.47 percentage points narrowed after fine-tuning. These are observations from two separately trained models, not evidence that pruning reliably improves accuracy: repeated controlled runs with matching initialization and a held-out test set would be needed. The pruned model also had higher validation loss at the final epoch, which is a useful reminder that loss and classification accuracy measure different aspects of prediction quality.

The unchanged 42.77 MB size is an especially instructive result. The dense tensors still contain the same number of elements. Removing the mask does not remove their storage or arithmetic footprint. The report's description of nonzero elements as effective parameters should not be read as a measured number of multiply-accumulates or a demonstration of accelerated execution. No inference latency, energy or memory benchmark is recorded. Rather than assuming a speedup, the next engineering step would be to use a suitable sparse execution strategy or structural graph transformation and measure deployment performance.

### Quantization — changing numerical representation

Pruning reduces the number of active connections; quantization reduces the precision needed to represent weights and, depending on the scheme, activations. One million FP32 weights occupy 4 MB of raw numerical storage. One million INT8 weights occupy 1 MB, ignoring scales, zero points, higher-precision biases, packing and other artifact overhead.

$$
M_{\rm bytes}=\frac{N b}{8}.
$$

Here N is the number of represented values and b is the bits per value. For the 12,075,464-parameter English–German model discussed earlier, FP32 parameter storage is approximately 48.30 MB and ideal all-INT8 storage is 12.08 MB, a 75% theoretical reduction. This is a calculation, not an actual quantized Transformer experiment; unsupported modules, scale metadata, buffers and packing mean real artifact sizes may differ.

#### Quantization mathematics: scale, zero point and rounding

The lecture illustrates symmetric signed INT8 quantization. The representable integer range of INT8 is −128 to 127; the symmetric example uses −127 to 127 around zero and computes scale from the maximum absolute weight:

$$
s=\frac{\max_i |w_i|}{127},\qquad
q=\operatorname{clip}\left(\operatorname{round}(w/s),-127,127\right),\qquad
\hat w=sq.
$$

For the lecture's largest absolute weight of 1.0412, the scale is 1.0412 / 127 ≈ 0.00819843. An illustrative weight of 0.3517 maps to integer 43 and reconstructs to approximately 0.352532. Its absolute reconstruction error is approximately 0.000832. Without clipping, nearest-integer rounding gives an error bounded by half the scale, so a larger scale means coarser quantization steps. Outliers can increase the scale and reduce precision for the rest of the distribution.

A more general affine quantizer introduces the integer zero point z:

$$
q=\operatorname{clip}(\operatorname{round}(x/s)+z,q_{\min},q_{\max}),\qquad
\hat x=s(q-z).
$$

For an asymmetric observed range, the scale can be obtained from (x_max − x_min) / (q_max − q_min), with a rounded and clipped zero point that maps real zero into the integer domain. Practical observers may adjust ranges, preserve zero coverage and handle degenerate constant tensors. Quantization parameters can be per-tensor, per-channel, or per group; different granularities trade off metadata and kernel complexity against approximation error. Symmetric weights and asymmetric activations are common possibilities, not mandatory choices.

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

For the actual lecture example with zero point 0, input 0.125 and scale 0.041, round(0.125 / 0.041) = 3. Multiplying back by the scale returns 0.123, an absolute error of 0.002 or 1.6% relative to the original. The model sees these rounded, floating-point values during training. This is not a measurement of final network accuracy and does not mean the model's performance decreases by the same percentage.

Observers estimate activation and weight ranges; master parameters remain in floating point so small optimizer updates can accumulate. Fake-quantized versions are used in forward computations, and the outputs may be fake-quantized before the next operation. Observers can be frozen later in training to stabilize quantization parameters.

A subtle mathematical issue is that round has zero derivative almost everywhere, so exact differentiation of rounding would block learning. A common straight-through estimator (STE) approximates the gradient of the fake-quantization operation as 1 within the representable range and may suppress it for clipped inputs. This is a surrogate gradient, not the exact derivative of rounding. It is the mechanism allowing the optimizer to update floating-point master weights despite the discrete forward constraint.

#### Layer fusion and batch-normalization folding

Separate convolution, batch normalization and ReLU layers may introduce intermediate fake-quantization boundaries that differ from the final deployed kernel. Fusion aligns the simulated graph with supported quantized operators.

For an affine convolution result Wx + b and inference-time batch-normalization parameters (mean μ, variance σ², learnable γ and β), the normalized result is:

$$
y=\gamma\frac{Wx+b-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta.
$$

With fixed inference running statistics, the normalization can be folded into new weights and biases (per output channel):

$$
W'=\frac{\gamma}{\sqrt{\sigma^2+\epsilon}}W,\qquad
b'=\frac{\gamma(b-\mu)}{\sqrt{\sigma^2+\epsilon}}+\beta.
$$

For one output channel with W = 2, b = 0.5, μ = 1, variance = 4, γ = 3 and β = 0.2 (ignoring epsilon for illustration), W' = 3 and b' = −0.55. For x = 2, the original convolution plus batch normalization gives 5.45, as does 3 × 2 − 0.55. ReLU remains a nonlinear operation but may be fused in the same execution kernel. This folding explains why fusion is more than merely grouping code; appropriate training-aware fusion must preserve batch-normalization training behavior until conversion or freezing.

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

#### Practical lab — quantizing a CIFAR-10 CNN and a vision-language model

This lab brought the preceding theory together in two different settings: a pretrained CNN for image classification and BLIP, a much larger pretrained model for visual question answering. What I found particularly useful was the difference between simply reducing numerical precision and actually measuring the resulting artifact and inference time.

**CNN setup.** The notebook loaded the provided best checkpoint of a CNN trained for 30 epochs on CIFAR-10. It contains four convolutional and three fully connected layers. The FP32 model gave a starting point of 15.97 MB and 2.70 ms average inference latency, measured by the supplied size and timing helpers.

- **Dynamic PTQ:** The quantization call requested linear and convolutional modules, but the resulting weight inspection confirmed INT8 conversion of the three linear layers; it did not demonstrate dynamically quantized convolutions. This explains why the compression is well short of the theoretical fourfold reduction of all FP32 weight storage.
- **Static PTQ:** A quantization-ready version of the CNN was initialized from the baseline state dictionary, using quantization/dequantization boundaries and the x86 quantization configuration. After observer preparation, 50 of 79 batches from the test loader were used for calibration. Conversion produced quantized weights in all four convolutional and three linear layers.
- **QAT:** The notebook mapped pretrained weights into the QAT-specific architecture (all keys matched), fused Conv–BatchNorm–ReLU and Linear–ReLU groups, selected the QNNPACK QAT configuration, prepared the model for fake quantization and fine-tuned it for five epochs. Training was followed by CPU conversion in evaluation mode and saving of the converted model. Weight inspection confirmed FP32 before final conversion and qint8 afterward in the seven convolutional and linear layers.

The lab makes the scale and zero-point calculation tangible. For example, the converted static model's input quantizer reported scale 0.0323 and zero point 62, with unsigned quantized activations. An illustrative normalized input value of 0.5 maps to:

$$
q=\operatorname{clip}_{[0,255]}(\operatorname{round}(0.5/0.0323)+62)=77.
$$

Its reconstructed value is $\hat{x}=0.0323(77-62)=0.4845$. The absolute rounding error is 0.0155. The example uses the reported rounded scale; the underlying implementation retains its actual scale precision. It illustrates how a fixed numerical grid introduces approximation error even when no clipping occurs.

**Recorded CNN comparison**

| Method | Model size (MB) | Storage reduction | Compression ratio | Latency (ms) | Speedup | Test accuracy |
|---|---:|---:|---:|---:|---:|---:|
| FP32 baseline | 15.97 | — | 1.00× | 2.70 | 1.00× | Not reported |
| Dynamic INT8 | 8.45 | 47.1% | 1.89× | 2.42 | 1.12× | Not reported |
| Static INT8 | 4.07 | 74.5% | 3.92× | 1.40 | 1.93× | Not reported |
| QAT INT8 | 4.00 | 74.9% | 3.99× | 1.36 | 1.99× | 86.58% |

These ratios use the rounded metrics in the notebook's final comparison table. For QAT, the storage calculation is:

$$
\text{storage reduction}=\left(1-\frac{4.00}{15.97}\right)\times100\%\approx74.95\%,
\qquad
\text{speedup}=\frac{2.70}{1.36}\approx1.99.
$$

The latency reduction is approximately 49.6%, which is not the same quantity as a 1.99× speedup. The size reduction approaches the ideal FP32-to-INT8 ratio of four, while the actual timing improvement depends on operator coverage, kernel implementations and hardware.

**QAT fine-tuning and evaluation.** The final saved notebook contains the following completed five-epoch run:

| Epoch | Training loss | Training accuracy |
|---:|---:|---:|
| 1 | 1.6515 | 73.21% |
| 2 | 1.6453 | 73.18% |
| 3 | 1.6214 | 73.56% |
| 4 | 1.6373 | 73.22% |
| 5 | 1.5816 | 74.10% |

Following conversion, the quantized model achieved **86.58% test accuracy** across the test loader (79 batches). The earlier, incomplete notebook snapshot had different training results; the table uses the completed run rather than splicing the two runs together. Training accuracy and test accuracy are different measurements, potentially affected by augmentation, training-mode behavior and quantization state, so their difference is not itself evidence of a generalization improvement. The lab did not report matching FP32, dynamic PTQ and static PTQ test accuracies, which means I cannot calculate the absolute accuracy cost of quantization or establish how much accuracy QAT recovered.

The QAT artifact was only 0.07 MB smaller and 0.04 ms faster than the static PTQ artifact in the reported comparison. These differences are small; without repeated measurements, they should not be treated as a definitive performance ranking. The main reason to consider QAT is its potential to adapt to rounding error when PTQ does not preserve sufficient quality, not an expectation that it will always compress more.

#### Dynamic quantization of BLIP for visual question answering

The second experiment extended the same principle to a multimodal transformer. BLIP combines visual representations with language processing, making it a useful example of why optimization matters beyond conventional image classifiers. The provided BLIP VQA base model and processor were loaded from a local cache, moved to CPU and used in evaluation mode.

The model was asked to describe an image of the Eiffel Tower. Dynamic INT8 quantization targeted its supported linear layers, rather than changing the architecture or retraining it. In this experiment, both the original and quantized model returned the same answer: `eiffel tower`.

| CPU VQA measurement | Original model | Dynamic INT8 | Improvement |
|---|---:|---:|---:|
| Model size | 1,467.72 MB | 508.19 MB | 65.4% smaller |
| Inference latency | 1.0653 s | 0.5352 s | 49.8% lower |
| Generated answer | eiffel tower | eiffel tower | Exact match on this example |

The storage saving is 959.53 MB and the compression ratio is about 2.89×. The inference speedup is approximately 1.99×. Not every operation or parameter is necessarily quantized; the result is consistent with supported linear operations accounting for a substantial part of the model.

For me, the interesting part is that the optimization reduced a roughly 1.47 GB model artifact to around 508 MB. On a constrained device or in a service running multiple models, that difference could change what is feasible to deploy. But storage size is not the same as peak RAM, and this one test does not establish that the model's language or visual understanding is unchanged in general.

**What I would test before deploying either model.** I would reserve a separate representative calibration split rather than calibrating on the test loader, compare every model against the same untouched evaluation set, record the backend and CPU configuration, and benchmark repeated runs with warm-up under identical input and batch conditions. For BLIP, I would evaluate a varied question/image dataset instead of relying on one matching answer. I would also measure peak memory and latency distributions (for example p50 and p95) rather than using artifact size and a single timing summary as substitutes.

The larger lesson is that deployment optimization is not just a matter of compressing weights. It involves choosing acceptable quality thresholds, understanding numerical approximations, accounting for target hardware and proving that a smaller artifact actually serves the intended task. This connects the model-building work in the previous modules directly to practical system design.

---

Course-based learning record. See the [source and reproducibility notes](README.md#attribution-and-reproducibility) for scope and limitations.
