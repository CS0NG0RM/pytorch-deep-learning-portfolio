# CNN interpretability and receptive fields

I used feature maps and gradient-based visualizations to examine how convolutional models respond to input images, while distinguishing sensitivity from causal evidence.

[Back to portfolio overview](README.md)

## Specialized approaches to computer vision

### Feature maps and receptive fields

A convolutional filter shares its weights across locations; it can detect related patterns wherever they appear. For an RGB image of 224 x 224 pixels, a fully connected layer producing 64 outputs has 9,633,856 weights and biases. A 3 x 3 convolution with 64 output channels has 1,792. These are different transformations with different output shapes, but the parameter counts illustrate the benefit of local connectivity and parameter sharing.

A receptive field is the input region that can influence a particular activation. Deep CNNs combine local features into more global ones as layers accumulate.

For layer kernel size k, stride s, dilation d, previous receptive field r and previous input jump j:

$$
r_{\mathrm{new}}=r+(k-1)dj,\qquad j_{\mathrm{new}}=js.
$$

Starting from r = 1 and j = 1, consider alternating 3 x 3 stride-1 padded convolutions and 2 x 2 stride-2 pooling on a 96 x 96 image:

| Stage | Feature-map spatial size | Theoretical receptive field |
|---|---|---|
| Input | 96 x 96 | 1 x 1 |
| Conv 1 | 96 x 96 | 3 x 3 |
| Pool 1 | 48 x 48 | 4 x 4 |
| Conv 2 | 48 x 48 | 8 x 8 |
| Pool 2 | 24 x 24 | 10 x 10 |
| Conv 3 | 24 x 24 | 18 x 18 |
| Pool 3 | 12 x 12 | 22 x 22 |
| Conv 4 | 12 x 12 | 38 x 38 |

Spatial dimensions shrink, yet the theoretical region influencing each activation grows. Padding means nominal receptive fields near boundaries may include positions outside the actual image. Effective influence can also be concentrated in a smaller region than the theoretical receptive field.

Early convolutional layers often respond to edges and texture; later layers can respond to combinations of shapes and object parts. A feature map is not simply a reconstructed picture: it represents activations of a learned filter.

The visualization notebook explores a small untrained CNN and pretrained ResNet-50, including forward hooks, intermediate activations and receptive-field concepts. The supplied notebook had no saved execution outputs; I therefore record the experiment design rather than a claimed empirical result.

A forward hook allows me to inspect internal activations without changing the model's architecture:

```python
import torch

def capture_features(model, layer, image):
    features = []

    def store(module, inputs, output):
        features.append(output.detach())

    handle = layer.register_forward_hook(store)
    try:
        model.eval()
        with torch.no_grad():
            model(image)
    finally:
        handle.remove()
    return features[-1]

maps = capture_features(model, model.layer4, image)
```

In this ResNet example the captured tensor contains the final spatial feature maps. The hook is removed after the forward pass to avoid accumulating unwanted state.

### Saliency maps - input sensitivity

A saliency map measures how a selected class score responds locally to changes in the input pixels. Instead of calculating derivatives only for learned parameters, PyTorch can differentiate the model score with respect to the input tensor itself.

An illustrative single-image implementation, assuming already-preprocessed input on the correct device:

```python
import torch

def input_saliency(model, image, target_class=None):
    model.eval()
    with torch.enable_grad():
        x = image.detach().clone().requires_grad_(True)
        logits = model(x)
        if target_class is None:
            target_class = logits.argmax(dim=1).item()
        score = logits[0, target_class]
        gradient, = torch.autograd.grad(score, x)
        return gradient.abs().amax(dim=1)[0].detach()
```

For RGB input, this reduces absolute gradients across the channel dimension. Other channel reductions are possible. A larger value indicates greater local sensitivity, regardless of whether an increase in the pixel value raises or lowers the score.

Evaluation mode avoids training-mode dropout and batch-normalization behavior. Unlike normal validation, gradient tracking must be enabled.

**Interpretation limit:** high sensitivity is not proof of causal reasoning, object recognition or correctness. Gradient saturation, noise, preprocessing and architectural structure can all affect saliency.

### Class activation maps and Grad-CAM

Grad-CAM uses the spatial feature maps of a target convolutional layer, usually a late convolutional block, and their gradients with respect to a selected class score.

For feature-map activation A_k and class score y_c:

$$
\alpha_k^c=\frac{1}{HW}\sum_{i,j}\frac{\partial y_c}{\partial A_{ij}^k},\qquad L^c=\mathrm{ReLU}\left(\sum_k\alpha_k^c A^k\right).
$$

Workflow:

1. Attach a hook to capture target-layer activations during the forward pass.
2. Select the target class score, not necessarily the predicted class.
3. Backpropagate that score and capture gradients corresponding to the feature maps.
4. Calculate the spatial mean of the gradient for each channel.
5. Form the weighted sum of the activation maps.
6. Apply ReLU to retain positive class-supporting signal.
7. Normalize and resize the heatmap to the input-image dimensions.
8. Overlay it on the image and remove hooks when finished.

In the ResNet-50 example, the late feature tensor has 2,048 channels at 7 x 7 spatial resolution for a 224 x 224 input. For batched tensors in NCHW layout, gradients are averaged across the height and width dimensions, typically dims (2, 3). The weights and activations then combine into one class-specific map. Interpolation smooths the heatmap visually but does not restore lost spatial detail.

The fruit-inspection assignment also introduced a simpler CAM based on the weights of the final classifier. For a ResNet with global average pooling, the captured final block output can be combined with the selected class weights without a backward pass:

```python
import torch.nn.functional as F

@torch.no_grad()
def class_map(model, image, class_idx):
    features = capture_features(model, model.layer4, image)[0]
    weights = model.fc.weight[class_idx]
    cam = torch.einsum("c,chw->hw", weights, features).relu()
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return F.interpolate(
        cam[None, None], size=image.shape[-2:],
        mode="bilinear", align_corners=False
    )[0, 0]
```

This example captures the final block output going into global average pooling, rather than the earlier convolution used in the exercise. It demonstrates the conventional CAM relationship between features and classifier weights; Grad-CAM instead derives the channel weights from gradients.

| Saliency | Grad-CAM |
|---|---|
| Input-pixel gradients | Internal activation maps and gradients |
| Fine-grained sensitivity | Coarser, spatial class-supporting regions |
| Requires differentiable input path | Requires accessible differentiable target feature layer |
| Absolute gradient often used | Positive weighted activations commonly used |

Both methods can help investigate shortcut learning and inspect examples, but neither proves that a model is trustworthy or unbiased. The discussion here explains the methods; no quantitative benchmark is claimed.

---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
