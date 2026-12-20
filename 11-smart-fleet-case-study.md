# Case study: optimizing a street-classification model

The final optimization assignment brought together pruning, selective quantization, layer fusion and QAT in a single deployment-oriented comparison.

[Documentation index](README.md) · [Portfolio overview](../README.md)

### Capstone — optimizing models for Metro City's Smart Fleet

The final assignment brings together the deployment techniques in a realistic scenario: an urban street-classification model has to run efficiently on resource-constrained systems. Rather than treating compression as the objective in isolation, the goal is to preserve useful predictions while reducing the resources required to make them.

#### Dataset and baseline

The supplied CleanStreetDataset contains 3,999 images split into 3,782 training, 100 development and 117 test examples. The three class indices are clean (0), litter (1) and recycle (2). Training images were resized to 224 × 224, randomly rotated by up to 15 degrees, horizontally flipped and subjected to color jitter. Both training and evaluation inputs used ImageNet channel normalization; evaluation omitted random augmentation. DataLoaders used a batch size of 32, with shuffling enabled only for training.

The StreetClassifier is a supplied QAT-ready ResNet-18 with ImageNet initialization and a three-class classification head. Its four residual stages use 64, 128, 256 and 512 channels, followed by adaptive global average pooling and a linear projection from 512 features to three logits. Residual addition uses a quantization-compatible FloatFunctional operation, with optional quantization and dequantization stubs at model boundaries. The supplied street-classification checkpoint was loaded for each fresh experiment. The initial test accuracy was 0.9915 (116 correct predictions out of 117), or approximately 99.15%.

This high starting accuracy is useful for detecting degradation after compression, but a small held-out set does not establish robustness to new streets, camera systems, lighting conditions or class distributions. Each additional error in this test set changes accuracy by about 0.855 percentage points.

#### Exercise 1 — magnitude-based pruning

The pruning exercise traversed convolutional and linear modules, applied either individual L1-magnitude pruning or L2-norm structured output-channel pruning, and returned the same model instance. The masks remain attached until the supplied finalization helper removes the reparametrization and writes the masked values into the weights. Neither operation physically reduces the tensor dimensions.

For an unstructured 50% pruning fraction, a binary mask $M$ defines the effective weights:

$$
W_{\mathrm{eff}}=W_{\mathrm{orig}}\odot M.
$$

Structured pruning instead scores groups, for example an output filter $j$ by $\lVert W_j\rVert_2=\sqrt{\sum_k W_{jk}^2}$, and masks entire groups with low norms. This does not automatically remove filters or their connected downstream inputs from the stored dense graph.

| Measurement | Fresh baseline | After unstructured pruning |
|---|---:|---:|
| Global sparsity (reported) | 0% | 50% |
| Test accuracy | 99.15% | 99.15% |
| Average inference per batch | 7.446 ms | 8.6 ms (rounded) |
| Speedup | 1.00× | 0.86× |

An earlier run also recorded 50% sparsity and identical accuracy, with 7.925 ms baseline latency and approximately 8.6 ms after pruning (0.92× speedup). The final local Exercise 1 unit test passed.

One useful debugging lesson came from rerunning pruning: accuracy worsened on repeated executions before resetting the model. The likely explanation was in-place pruning of weights that had already been masked. When each operation removes 50% of the remaining eligible weights, the idealized cumulative sparsity is $S_n=1-(1-0.5)^n$: 50%, 75%, 87.5% and 93.75% across four successive operations (subject to rounding and mask handling). Reloading the original checkpoint restored the 0% baseline sparsity and reproduced the expected 50% sparsity and accuracy. This is why independent experiments need genuinely fresh starting states.

The final run was approximately 15.5% slower, not faster. Dense kernels still process zero-weight locations, and reparametrization overhead or timing variability may contribute. This result is more informative than simply copying the reference benchmark's 1.29× speedup: it demonstrates that sparsity alone is not a deployment speed guarantee.

#### Exercise 2 — selective dynamic quantization

The next experiment made an independent, evaluation-mode CPU copy, selected an available quantization engine on a best-effort basis, and applied dynamic INT8 quantization only to linear layers. No calibration or retraining was needed. The convolutional backbone remained FP32.

The final classifier has 512 × 3 = 1,536 weights and three biases. The ideal raw weight-storage saving from FP32 to INT8 for those weights alone is:

$$
1536(4-1)=4608\ \text{bytes}=4.5\ \text{KiB}.
$$

Actual serialized savings may differ because packed parameters, scales, zero points and other metadata also consume storage. Compared with the millions of convolutional parameters in ResNet-18, the quantized head is tiny.

| CPU measurement | FP32 | Dynamic INT8 |
|---|---:|---:|
| Test accuracy | 99.15% | 99.15% |
| Average forward latency, batch of 32 | 882.00 ms | 910.04 ms |
| Latency reduction | — | −3.2% |

There was no observed accuracy reduction, but selective dynamic quantization did not accelerate this CNN. The runtime quantization overhead at the small classifier, limited operator coverage and ordinary CPU benchmark variability could all contribute. The exact cause was not isolated. This provides a useful contrast with the earlier BLIP experiment, where quantizing supported linear operations reduced storage by 65.4% and nearly halved the recorded latency. The appropriate precision strategy depends on which operations dominate the architecture.

#### Exercise 3 — recursive fusion and numerical verification

The fusion routine visits named children recursively, scans adjacent layers in Sequential containers and prioritizes Conv–BatchNorm–ReLU triples before Conv–BatchNorm, Conv–ReLU and Linear–ReLU pairs. It temporarily enters evaluation mode for folding and restores the training state afterward. It modifies the supplied model in place.

Batch-normalization folding, derived earlier, replaces the convolution weight and bias with equivalent inference-time values:

$$
W'=\frac{\gamma}{\sqrt{\sigma^2+\epsilon}}W,\qquad
b'=\frac{\gamma(b-\mu)}{\sqrt{\sigma^2+\epsilon}}+\beta.
$$

The small supplied verification model produced three ConvReLU2d modules and one LinearReLU module; folded or fused positions became Identity modules, preserving Sequential indexing. Its output shape remained (2, 3) and the maximum absolute difference between the original and fused outputs was $1.11759\times10^{-8}$, matching the expected result. This establishes numerical agreement for those tested inputs, not an exhaustive equivalence proof. The graded template skips unmatched patterns; a general-purpose fusion utility would also catch failures in unsupported matched configurations and preserve individual submodule states where necessary.

#### Exercise 4 — QAT fine-tuning, conversion and benchmarking

The QAT preparation function worked on a deep copy, selected the quantization backend (fbgemm by default), fused eligible modules, attached the QAT configuration, returned the model to training mode and inserted observers and fake-quantization modules. The assignment used evaluation-mode BN folding in its fusion routine; workflows that need continued learning of BN statistics would instead use a training-aware fusion path.

During fine-tuning the floating-point master weights remain trainable, while the forward pass approximates lower-precision arithmetic. This is the same idea covered in the earlier worked quantization example: round to the integer grid, clamp to its representable range and dequantize back to floating point so training can continue.

The final logged run completed one epoch in 396.36 seconds (about 6 minutes 36 seconds), with loss 0.0229 and both best and final development accuracy of 1.0000. The best and final checkpoints were saved, the model was converted to INT8, and the converted checkpoint was saved as quantized_int8_model.pt. Evaluation was then performed on CPU.

| Measurement | Baseline FP32 | Converted QAT INT8 |
|---|---:|---:|
| Model artifact size | 42.72 MB | 10.79 MB |
| Average CPU inference per batch | 791.0 ms | 240.9 ms |
| Size reduction | — | 74.7% |
| Latency reduction | — | 69.6% |
| Speedup | 1.00× | 3.28× |
| Test accuracy (raw printed display) | 0.99% | 0.99% |

The test-accuracy display has an apparent formatting defect: the baseline was previously measured at roughly 0.99 as a fraction, so printing the rounded fraction followed by a percent sign likely denotes about 99%, not 0.99%. Both values are reported exactly as printed rather than inventing the underlying unrounded test accuracies. Identical rounded values do not prove identical numbers of correct predictions. The 100% development accuracy is a separate, verified logged measurement on the 100-image development split.

The storage and latency benefits can be calculated from the actual output:

$$
\text{compression ratio}=\frac{42.72}{10.79}\approx3.96,
\qquad
\text{speedup}=\frac{791.0}{240.9}\approx3.28.
$$

$$
\text{latency reduction}=\left(1-\frac{240.9}{791.0}\right)\times100\%\approx69.55\%.
$$

This saves about 31.93 MB per stored model artifact and 550.1 ms per measured batch. The compression is close to the ideal fourfold change in raw numerical weight storage when moving from 32 to 8 bits.

The reference output listed much larger absolute artifacts (512.22 MB and 128.31 MB) and different timings; the reason for that difference is not established by the supplied materials. I retain the measured values rather than substituting the reference figures. The experiments also used separate baselines and timing conditions, so comparing their relative gains is informative but not a controlled head-to-head latency ranking.

#### What the capstone taught me

| Technique | Observed outcome | Engineering implication |
|---|---|---|
| Unstructured pruning | 50% sparsity, unchanged measured accuracy, slower inference | Masks are not equivalent to physical graph compression |
| Dynamic linear quantization | Unchanged measured accuracy, 3.2% latency increase | Quantize the operations that actually dominate the workload |
| Fusion | Four fused groups and maximum output error near $10^{-8}$ on a toy model | Verify numerical behavior before altering the execution graph |
| QAT and INT8 conversion | 74.7% smaller artifact and 3.28× faster CPU inference | Broader quantized operator coverage can deliver meaningful deployment gains |

What makes this assignment useful is that not every optimization produced a positive result. I had to distinguish numerical properties, like sparsity and precision, from operational measurements, like size and latency. QAT delivered the strongest observed deployment benefits in this case, whereas the simplest optimization approaches maintained quality but did not improve timing.

For a real smart-fleet deployment, I would expand the evaluation to geographically independent street images, review per-class false negatives (especially missed litter), establish a latency budget on the target device, measure peak RAM and battery use, benchmark repeated runs at batch size one as well as larger batches, and version the exact model artifact together with its preprocessing and backend configuration. The course exercise demonstrates an optimization workflow, not a fully validated production service.

---

Course-based learning record. See the [source and reproducibility notes](README.md#attribution-and-reproducibility) for scope and limitations.
