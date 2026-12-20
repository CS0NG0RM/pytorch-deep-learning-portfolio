# Smart Fleet case study: optimizing a street-classification model

[Back to portfolio overview](README.md)

The Smart Fleet assignment used a street classifier for fleet-based urban scene monitoring. I used a pretrained ResNet-18 to classify images into clean, litter and recycle categories. The goal was to understand how different model optimization approaches affect a CPU deployment, not just classification accuracy.

## Model and evaluation

The model used ImageNet-pretrained features with a three-class classification head. Training applied image augmentation, while validation and test preprocessing were deterministic. The baseline correctly classified 116 of 117 test images (99.15%). With that test set, one additional error changes accuracy by about 0.85 percentage points.

## Pruning

I applied magnitude-based pruning to the convolutional and linear layers. Masking half of the targeted weights preserved 99.15% test accuracy, but ran at about 0.86× the unpruned model’s speed in that benchmark. The pruning benchmark’s device and inference batch size were not recorded, so its absolute timings are not directly comparable to the later CPU measurements. Tensor shapes stayed unchanged, so dense operations still processed the zero-valued weights.

An important practical detail is to start each independent experiment from the same pretrained checkpoint. Applying pruning repeatedly to an already pruned model can increase sparsity beyond the intended level.

## Dynamic quantization

I quantized the final linear classifier to INT8. Test accuracy remained 99.15%, while CPU latency at batch size 32 increased from about 882 ms to 910 ms. Most of the computation remained in the convolutional backbone. Dynamic quantization is more attractive for architectures dominated by supported linear layers.

## Layer fusion

I combined eligible convolution, batch normalization and activation layers before quantization. Fusion preserved the tested forward outputs to within ordinary floating-point numerical error.

The [model compression chapter](10-model-compression.md) explains the batch-normalization folding mathematics behind this operation.

## Quantization-aware training

I prepared a copy of the model with observers and fake quantization, fine-tuned it, then converted it to INT8 for CPU inference.

| Measurement | FP32 | INT8 after QAT |
|---|---:|---:|
| Model size | About 43 MB | About 11 MB |
| Average inference time per batch | About 790 ms | About 240 ms |

The model was approximately 75% smaller and inference was more than three times faster. After one fine-tuning epoch, development accuracy reached 100% on 100 images. The test log displayed both accuracy fractions as 0.99 (with a percent sign appended). If evaluated on the same 117 test images using sample-wise accuracy, rounding to two decimal places uniquely implies 116/117 correct predictions (99.15%) for both models. This is a reconstruction from the logged values, not a separately verified prediction count.

The relationship between latency and speedup is simple:

$$
S=\frac{t_{\mathrm{baseline}}}{t_{\mathrm{optimized}}}
$$

With the rounded measurements, $S$ is approximately $790/240$, or 3.3.

## Comparing deployment artifacts

The final QAT comparison ran on CPU. The dynamic quantization benchmark used batches of 32 RGB images at 224 x 224; the QAT benchmark was run separately, and its inference batch size was not preserved. Speedups are therefore calculated only relative to the baseline of each benchmark. A reusable CPU benchmarking pattern for FP32 and INT8 models:

```python
import torch
from torch.utils.benchmark import Timer

@torch.inference_mode()
def benchmark_cpu(model, batch):
    model = model.cpu().eval()
    batch = batch.cpu()

    def forward():
        model(batch)

    for _ in range(5):
        forward()

    timing = Timer(
        stmt="forward()", globals={"forward": forward}, num_threads=1
    ).blocked_autorange(min_run_time=1)
    return timing.median

fp32_time = benchmark_cpu(fp32_model, example_batch)
int8_time = benchmark_cpu(int8_model, example_batch)
speedup = fp32_time / int8_time
```

Using fixed CPU threads, warm-up and repeated measurements makes the comparison more meaningful. The reported measurements above come from the coursework benchmark.

## What I learned

Model optimization requires a distinction between the numerical properties of the network and the actual cost of executing it. Pruning and selective dynamic quantization did not speed up this CNN in the recorded tests, whereas broader INT8 conversion produced substantial gains.

This reinforced why I evaluate optimization methods against the baseline on the intended hardware, rather than assuming sparsity or lower precision will produce a speedup.

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
