# Case study: optimizing a street-classification model

[Back to portfolio overview](README.md)

I used a pretrained ResNet-18 to classify images into clean, litter and recycle categories. The goal was to understand how different model optimization approaches affect a CPU deployment, not just classification accuracy.

## Model and evaluation

The model used ImageNet-pretrained features with a three-class classification head. Training applied image augmentation, while validation and test preprocessing were deterministic. The supplied baseline achieved about 99% test accuracy on a small set of 117 images.

## Pruning

I applied magnitude-based pruning to the convolutional and linear layers. Masking half of the targeted weights preserved the observed test accuracy, but did not make inference faster. Tensor shapes stayed unchanged, so dense operations still processed the zero-valued weights.

An important practical detail is to start each independent experiment from the same pretrained checkpoint. Applying pruning repeatedly to an already pruned model can increase sparsity beyond the intended level.

## Dynamic quantization

I quantized the final linear classifier to INT8. It did not improve inference latency because most of the computation remained in the convolutional backbone. Dynamic quantization is more attractive for architectures dominated by supported linear layers.

## Layer fusion

I combined eligible convolution, batch normalization and activation layers before quantization. Fusion preserved the tested forward outputs to within ordinary floating-point numerical error.

The [model compression chapter](10-model-compression.md) explains the batch-normalization folding mathematics behind this operation.

## Quantization-aware training

I prepared a copy of the model with observers and fake quantization, fine-tuned it, then converted it to INT8 for CPU inference.

| Measurement | FP32 | INT8 after QAT |
|---|---:|---:|
| Model size | About 43 MB | About 11 MB |
| Average inference time per batch | About 790 ms | About 240 ms |

The model was approximately 75% smaller and inference was more than three times faster. The development accuracy reached 100% on a set of 100 images. The available output does not establish precise comparative test accuracy after QAT.

The relationship between latency and speedup is simple:

$$
S=\frac{t_{\mathrm{baseline}}}{t_{\mathrm{optimized}}}
$$

With the rounded measurements, $S$ is approximately $790/240$, or 3.3.

## Comparing deployment artifacts

The final assignment compared models using the same input shape and execution device. The following is an illustrative CPU benchmark for a prepared FP32 or converted INT8 model:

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

Using fixed CPU threads, warm-up and repeated measurements makes the comparison more meaningful. The recorded coursework used its own timing helper; this is a reusable version of the benchmarking idea, not a rerun of the reported results.

## What I learned

Model optimization requires a distinction between the numerical properties of the network and the actual cost of executing it. Pruning and selective dynamic quantization did not speed up this CNN in the recorded tests, whereas broader INT8 conversion produced substantial gains.

For a real deployment, I would assess class-specific errors, benchmark on the target hardware under consistent conditions and test representative new images. A smaller artifact and lower latency are useful, but they must be evaluated alongside predictive quality.

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
