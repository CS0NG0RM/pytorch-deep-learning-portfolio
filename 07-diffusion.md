# Diffusion and image generation

I explored the relationship between noise prediction, iterative denoising, text conditioning and latent image representations.

[Back to portfolio overview](README.md)

### Diffusion - learning to generate images

The diffusion lesson shifts from recognizing visual patterns to generating new images.

A forward process gradually adds Gaussian noise to an image representation. A standard noise-prediction diffusion formulation can express the noisy sample at timestep t directly:

$$
x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\epsilon,\qquad \epsilon\sim\mathcal{N}(0,I).
$$

Here, x_0 is a clean sample, $\bar{\alpha}_t$ controls the remaining signal and $\epsilon$ is sampled noise. A denoising model receives x_t and timestep t and predicts the noise component in the common epsilon-prediction formulation. Other parameterizations can predict the clean sample or a velocity-like quantity instead.

A common training objective is the mean squared error between sampled and predicted noise. In an illustrative scalar example with a clean value of 1, sampled noise of -0.5 and remaining signal coefficient $\bar{\alpha}=0.64$, the noisy value is 0.8 x 1 + 0.6 x (-0.5) = 0.5. If the network predicts noise -0.3 rather than -0.5, its squared noise-prediction error is 0.04. This shows why uncertainty in the noise prediction propagates into the denoising estimate and motivates successive refinement. At inference, generation begins from random noise; a scheduler repeatedly uses the model's estimates to construct less noisy samples. Some schedulers add fresh stochastic noise, while others are deterministic given their initial state.

Predicting all the noise does not mean that removing a single prediction will yield a high-quality image: at high noise levels, estimates are uncertain. Iterative sampling allows successive refinement. Text conditioning guides the process toward representations associated with the prompt.

### Stable Diffusion and image generation walkthrough

Stable Diffusion performs the denoising process in a compressed latent representation rather than full-resolution RGB space.

The text encoder produces conditioning embeddings. A denoising network and scheduler iteratively refine random latents, and the VAE decoder maps the final latents to an RGB image.

For a typical 512 x 512 image, the RGB representation has 786,432 scalar values. A four-channel 64 x 64 latent tensor has 16,384, or 48 times fewer elements. This is a representation-size comparison, not a 48-fold guarantee in end-to-end memory or computation.

The lecture introduced Hugging Face Diffusers and Stable Diffusion 2 Base. The pipeline wraps text encoding, denoising and decoding for inference.

Important inference controls:

| Control | Purpose |
|---|---|
| prompt | Desired image content and attributes |
| negative_prompt | Conditions the generation away from specified concepts |
| num_inference_steps | Number of iterative denoising steps; speed/quality trade-off |
| guidance_scale | Strength of text conditioning; very high values can create artifacts |
| num_images_per_prompt | Number of generated variants |
| generator / seed | Controls random starting conditions |
| dtype / model variant | Precision and memory characteristics |
| callbacks | Inspect intermediate denoising states |

A seeded generator is stateful; reusing it without resetting advances its random sequence. Exact image reproducibility also depends on model revision, scheduler, settings, hardware and software implementation.

Intermediate latent states can be decoded for inspection, but those previews are not literal pixel-space diffusion noise. They tend to evolve from abstract structure to more defined imagery.

In the generation lab, resetting the seed allowed me to compare inference settings against the same starting noise.

```python
import torch

def generate(pipe, prompt, steps, seed=42):
    generator = torch.Generator(device=pipe.device).manual_seed(seed)
    return pipe(
        prompt=prompt,
        num_inference_steps=steps,
        generator=generator,
    ).images[0]
```

This assumes an already loaded Stable Diffusion pipeline. Recreating the generator on each call helps isolate the effect of changing the step count.

### Practical lab - Stable Diffusion and pixel-space DDPM

I experimented with seeded image generation, guidance and the number of inference steps. Resetting the random generator is important when comparing a change in one parameter, because otherwise the initial noise changes as well.

In the pixel-space DDPM example, the predicted clean image became recognizable before the actual noisy sample. This helped me distinguish a prediction of the original sample from one scheduler update. The two processes can be described using the forward diffusion equation above. Solving for the estimated clean image gives:

$$
\hat{x}_0 = \frac{x_t-\sqrt{1-\bar{\alpha}_t}\hat{\epsilon}}{\sqrt{\bar{\alpha}_t}}.
$$

The scheduler refines the noisy sample over successive steps. Stable Diffusion performs this process in latent space instead, then decodes the final representation using a VAE.

### Practical project - fruit quality inspection and synthetic data generation

I used a pretrained ResNet-50 to examine how a fruit-quality classifier represents an image. Forward hooks captured feature maps from selected layers, and interpolation made the maps easier to compare at the original image resolution. The channel with the largest mean activation served as a visualization heuristic, not as proof of class-specific importance.

I then compared input saliency with a simplified CAM using the classifier weights. For global average pooled features, conventional CAM is a weighted channel sum:

$$
M_c(h,w)=\sum_k w_{ck}A_k(h,w).
$$

The hook in the exercise captured an earlier convolution rather than the final pooled input features, so the resulting map is an approximation. The distinction matters when interpreting what a heatmap actually represents.

I also generated a synthetic damaged-fruit image using Stable Diffusion. An end-of-step callback decoded intermediate latents into visible images, illustrating how the denoising process develops structure. Synthetic examples could help with rare defect categories, but their value for training would need to be tested on real, held-out images.
To inspect the generation process, I can capture selected latent states through the pipeline callback:

```python
frames = {}

@torch.no_grad()
def capture_frame(pipeline, step, timestep, state):
    if step in {0, 9, 24, 49}:
        latent = state["latents"] / pipeline.vae.config.scaling_factor
        decoded = pipeline.vae.decode(latent, return_dict=False)[0]
        frames[step] = pipeline.image_processor.postprocess(
            decoded, output_type="pil"
        )[0]
    return state

# Example for the Stable Diffusion pipeline used in the lab
result = pipe(
    prompt="a photograph of a mango",
    num_inference_steps=50,
    callback_on_step_end=capture_frame,
    callback_on_step_end_tensor_inputs=["latents"],
)
```

The selected zero-based steps are visualized using the VAE decoder. The callback observes the existing latents and returns the state unchanged, so it does not intentionally alter the denoising trajectory.


---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
