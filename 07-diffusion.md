# Diffusion and image generation

[Back to portfolio overview](README.md)

## Noise prediction and denoising

The diffusion lab helped me understand the difference between the noisy state of an image and the model's prediction of its original representation.

A forward diffusion process can express the noisy sample at timestep $t$ as:

$$
x_t=\sqrt{\bar{\alpha}_t}x_0+\sqrt{1-\bar{\alpha}_t}\epsilon,
\qquad \epsilon\sim\mathcal{N}(0,I).
$$

For a noise-predicting model, the estimate of the original sample is:

$$
\hat{x}_0=\frac{x_t-\sqrt{1-\bar{\alpha}_t}\hat{\epsilon}}{\sqrt{\bar{\alpha}_t}}.
$$

For example, with $x_0=1$, noise $\epsilon=-0.5$ and $\bar{\alpha}_t=0.64$, the noisy value is 0.5. If the model predicts noise of -0.3 instead of -0.5, the estimated clean value becomes $(0.5+0.18)/0.8=0.85$. The error in the noise prediction therefore propagates into the image estimate. At higher noise levels, dividing by a smaller remaining signal coefficient can amplify that error.

In the 100-step pixel-space DDPM bedroom example, the estimated clean image became recognizable before the actual noisy sample. The figure shows the two states at the same steps.

![Saved DDPM comparison of clean estimates and noisy samples](figures/ddpm-clean-estimate.png)

*Recorded lab output: pretrained bedroom DDPM, 100 denoising steps.*

## Stable Diffusion and reproducibility

I used Stable Diffusion 2 Base through Hugging Face Diffusers, on CUDA with FP16 weights. Rather than operating directly on RGB pixels, the model denoises a compressed latent representation and uses a VAE decoder to create the image.

Classifier-free guidance combines conditional and unconditional predictions:

$$
\hat{\epsilon}=\epsilon_{\mathrm{uncond}}+
w(\epsilon_{\mathrm{cond}}-\epsilon_{\mathrm{uncond}}).
$$

The scale $w$ controls the strength of the conditioning.

The saved 40-step generation experiment showed why resetting the random generator matters. Reusing the same generator produced a different image, while recreating it with seed 42 reproduced the original rendered image.

![Fixed seed comparison from the saved generation outputs](figures/diffusion-seed-comparison.png)

*Same prompt and step count; the middle run advances the generator state.*

A fresh generator for each run keeps the initial random state consistent:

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

## Inspecting the denoising process

A callback recorded the latent representation at each of the 40 steps and decoded it for inspection. The saved trajectory made it possible to see how visual structure gradually formed.

![Forty decoded latent states from the original generation lab](figures/diffusion-latent-trajectory.png)

*Recorded lab output; intermediate latents were decoded to image space for visualization.*

## Synthetic defect generation

In the fruit inspection assignment, I used the same diffusion pipeline to generate a worm-damaged mango with seed 42 and 50 steps, using intact fruit as negative conditioning. The exercise covered generating potential synthetic examples for rare defects; the fruit classifier was not retrained on the synthetic output.

---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
