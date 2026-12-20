# Diffusion and image generation

I explored the relationship between noise prediction, iterative denoising, text conditioning and latent image representations.

[Documentation index](README.md) · [Portfolio overview](../README.md)

### Diffusion — learning to generate images

The diffusion lesson shifts from recognizing visual patterns to generating new images.

A forward process gradually adds Gaussian noise to an image representation. A standard noise-prediction diffusion formulation can express the noisy sample at timestep t directly:

```text
x_t = sqrt(ᾱ_t) x_0 + sqrt(1 − ᾱ_t) ε
ε ~ N(0, I)
```

Here, x_0 is a clean sample, ᾱ_t controls the remaining signal and ε is sampled noise. A denoising model receives x_t and timestep t and predicts the noise component in the common epsilon-prediction formulation. Other parameterizations can predict the clean sample or a velocity-like quantity instead.

A common training objective is the mean squared error between sampled and predicted noise. In an illustrative scalar example with a clean value of 1, sampled noise of −0.5 and remaining signal coefficient ᾱ = 0.64, the noisy value is 0.8 × 1 + 0.6 × (−0.5) = 0.5. If the network predicts noise −0.3 rather than −0.5, its squared noise-prediction error is 0.04. This shows why uncertainty in the noise prediction propagates into the denoising estimate and motivates successive refinement. At inference, generation begins from random noise; a scheduler repeatedly uses the model's estimates to construct less noisy samples. Some schedulers add fresh stochastic noise, while others are deterministic given their initial state.

Predicting all the noise does not mean that removing a single prediction will yield a high-quality image: at high noise levels, estimates are uncertain. Iterative sampling allows successive refinement. Text conditioning guides the process toward representations associated with the prompt.

### Stable Diffusion and image generation walkthrough

Stable Diffusion performs the denoising process in a compressed latent representation rather than full-resolution RGB space.

```text
Text prompt → Tokenizer → Text encoder → Conditioning
                                              ↓
Random latents → Denoising network ↔ Scheduler → Refined latents
                                                  ↓
                                             VAE decoder
                                                  ↓
                                             RGB image
```

For a typical 512 × 512 image, the RGB representation has 786,432 scalar values. A four-channel 64 × 64 latent tensor has 16,384, or 48 times fewer elements. This is a representation-size comparison, not a 48-fold guarantee in end-to-end memory or computation.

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

### Practical lab — Stable Diffusion and pixel-space DDPM

The subsequently supplied notebook, `C3_M2_Lab_3_stable_diffusion (1).ipynb`, contains saved execution outputs from the hands-on generation lab. It demonstrates pretrained inference, not training a diffusion model from scratch.

**Model loading and reproducibility.** The notebook logs CUDA as the selected device and successful loading of `stabilityai/stable-diffusion-2-base`. A course-provided helper checks the local model snapshot; pipeline initialization uses a local cache, `local_files_only=True`, FP16 weights and half-precision computation. There is no measured GPU memory or inference-time benchmark in the saved outputs. Offline initialization requires all relevant model files to already be available.

The first prompt describes a puppy riding a skateboard in Times Square. At 40 inference steps and seed 42, the notebook demonstrates three distinct random-state behaviors:

| Run | Generator treatment | Recorded result |
|---|---|---|
| Initial image | Newly seeded generator, seed 42 | Saved image |
| Second image | Same generator, state advanced | Different saved image |
| Reset runs | Fresh generator initialized with 42 for each call | Same saved rendered image as the initial run |
| Batched variations | Three images requested per prompt | Saved three-image figure |

I compared the decoded RGB pixels of the embedded notebook figures: the second figure differed from the first, whereas both reset figures matched the first exactly. This verifies reproducibility of the saved visual outputs within the recorded environment; it does not guarantee bitwise equivalence on another GPU, software version or scheduler.

**Parameter experiments and controls.** The notebook also specifies several experiments that illustrate the need to hold other variables constant:

- Inference steps: 10, 50 and 200 on a dog-in-a-park prompt. The saved progress widgets are present, but no completed comparison figure is available; the code reuses one advancing generator, so even completed runs would not isolate step count.
- Classifier-free guidance: scales 5, 7.5 and 12 on a surreal landscape. The planned loop correctly resets the generator each time; no saved execution output establishes a visual outcome.
- Negative prompting: with and without a list of unwanted objects, anatomical distortions, blur and text, using 30 steps and matched fresh seeds. This comparison has no saved outputs. Negative conditioning can steer generation but does not guarantee the exclusion of a concept.

Classifier-free guidance combines a conditional noise prediction with an unconditional (or negative-conditioned) one:

```text
ε_guided = ε_uncond + w × (ε_cond − ε_uncond)
```

Here, w is the guidance scale. This amplifies the difference between predictions associated with the desired and alternative conditioning; extreme values can compromise realism. It is not a hard constraint on generated content.

**Latent-space trajectory.** A completed 40-step run captures each intermediate latent state with a callback. The prompt again features a puppy on a skateboard, with cars supplied as a negative prompt. The callback rescales latents by the model-specific VAE factor (0.18215 in this notebook), decodes them without gradients, converts NCHW tensors to HWC arrays, clips and scales pixel values, and writes PNG snapshots. The saved 8 × 5 figure contains all 40 decoded steps. For independent implementations, the VAE scale should come from the model configuration, and the callback interface should be matched to the installed library version. Decoding at every step creates extra overhead and should not be included in an uninstrumented inference-speed benchmark.

**Pixel-space diffusion: bedroom generation.** The second half of the lab loads `google/ddpm-ema-bedroom-256` through DDPMPipeline and accesses the denoiser and scheduler separately. An initial configuration prints 1,000 inference steps, but the executed comparison overrides it to 100. The saved ten-panel figure displays steps 0, 25, 50, 75 and 100, comparing the estimated clean image to the actual noisy state.

| Step | Estimated clean image | Actual state |
|---:|---|---|
| 0 | Indistinct, heavily noisy colors | Random-looking static |
| 25 | Blurry room layout begins emerging | Mostly static |
| 50 | Window, ceiling fan and room layout visible | Still dominated by noise |
| 75 | More refined room features | Recognizable structure with substantial noise |
| 100 | Coherent yellow bedroom | Coherent yellow bedroom |

For an epsilon-predicting model, the estimate of the clean sample follows from rearranging the forward process:

```text
x̂_0 = (x_t − sqrt(1 − ᾱ_t) × ε̂) / sqrt(ᾱ_t)
```

The scheduler uses this information to update the noisy state rather than treating an early clean-image estimate as the final result. The saved figure makes this distinction visible: the estimated image reveals semantic structure well before the noisy state does.

| Pixel-space DDPM in lab | Stable Diffusion 2 Base in lab |
|---|---|
| Direct 256 × 256 bedroom image generation | Text-conditioned latent generation |
| 100 executed comparison steps | 40 executed trajectory steps |
| Unconditional bedroom-domain model | Prompt and negative-prompt conditioning |
| Image-space noisy states | Intermediate latents decoded through VAE for inspection |

These are different models, resolutions and sampling procedures; their step counts are not a controlled comparison of generation quality or runtime. The optional interactive generation widget has no saved output.

**Completion scope:** the notebook provides verified saved outputs for model loading, seeded generation, three-image generation, latent trajectory visualization and pixel-space DDPM analysis. Some parameter sweeps and the interactive widget remain unverified. The graded vision quiz was subsequently attempted in the learning workflow, with no numerical quiz score supplied. The following fruit assignment notebook records successful local tests for every graded function. A subsequent dashboard confirmed progression into Module 3.

### Practical project — fruit quality inspection and synthetic data generation

The assignment integrates model interpretability and generative AI in an industrial visual-inspection scenario. Its curated dataset contains healthy and rotten apples, mangoes and tomatoes. A course-provided ResNet-50, previously adapted to binary classification (fresh = 0, rotten = 1), was loaded successfully on CUDA. This is a model audit and inference exercise, not a new supervised training run.

**Exercise 1: feature hierarchy.** Forward hooks were registered on the initial convolution and on the first convolution of the first bottleneck block in each residual stage. A no-gradient forward pass captured intermediate feature tensors; the handles were subsequently removed.

| Captured layer | Saved tensor shape |
|---|---|
| Initial convolution | (1, 64, 112, 112) |
| Stage 1, first block convolution 1 | (1, 64, 56, 56) |
| Stage 2, first block convolution 1 | (1, 128, 56, 56) |
| Stage 3, first block convolution 1 | (1, 256, 28, 28) |
| Stage 4, first block convolution 1 | (1, 512, 14, 14) |

The expanding channel dimension and contracting spatial dimensions illustrate the feature hierarchy. These are selected internal bottleneck convolutions, not the output shapes of complete residual stages. The recorded shapes matched the expected output and all local tests passed.

**Exercise 2: representative feature-map strip.** The function computes the spatial mean for each activation channel, selects the channel with the largest signed mean, keeps the batch and channel axes, resizes the map to 224 × 224 using bilinear interpolation with corner alignment disabled, and applies min-max scaling with a small numerical safeguard. Each of the five returned tensors had shape (1, 1, 224, 224), matching the expected result. The notebook contains saved visualizations and all local tests passed.

A representative channel is not necessarily the most important one for the final class prediction. The mean is a heuristic for visual exploration, not a class-specific attribution or a measure of causal influence. Upsampling also does not restore spatial information lost at deeper stages.

**Exercise 3: input saliency.** The image was cloned and detached, then marked for gradient tracking. The target class logit was differentiated with respect to the input. Summing absolute gradient values across RGB channels gives a two-dimensional sensitivity map; shifting by the minimum and dividing by the shifted maximum plus epsilon normalizes it.

The recorded output was 224 × 224, with minimum 0.0 and maximum 1.0. All local tests passed. A saved rotten-apple example targeted class 1. The output shows sensitivity in normalized model-input coordinates; local gradient magnitude is not proof of causal impact or model reliability.

**Exercise 4: simplified Class Activation Mapping (CAM).** Unlike Grad-CAM, conventional CAM weights feature channels directly with the corresponding classifier weights when global average pooling feeds a linear classifier:

```text
CAM_c(h,w) = Σ_k W[c,k] A_k(h,w)
```

The exercise captured the third convolution of the last residual bottleneck, used the selected final fully connected class-weight vector in an Einstein summation to reduce the channel dimension, applied ReLU, normalized and interpolated to the input resolution. No backward pass was needed. Because the chosen convolution is upstream of the final batch normalization, residual addition and activation in standard ResNet-50, this assignment's simplified map is an approximation, rather than an exact decomposition of the final classifier logit. Its normalization subtracts the minimum but divides by the unshifted maximum plus epsilon; it therefore need not attain 1 when the minimum is positive.

The saved heatmap had shape (224, 224), minimum 0.0 and maximum 0.9886836. All local tests passed. The notebook also contains saved example visualizations. Neither these demonstrations nor unit-test success establish dataset-level accuracy, faithful attribution or an operational fruit-quality system.

| Graded exercise | Recorded local test outcome |
|---|---|
| Feature hierarchy | All tests passed |
| Feature-map strip | All tests passed |
| Saliency map | All tests passed |
| Simplified CAM | All tests passed |

The official submission score was not supplied, so this is not reported as a verified final grade.

**Optional synthetic defect generation.** The notebook loaded the cached Stable Diffusion 2 Base pipeline on CUDA in FP16. A worm-damaged mango was requested, with fresh/intact fruit supplied as negative conditioning, seed 42 and 50 steps. The saved output log confirms the generated image was written to a prompt-derived directory as `synthetic/a_mango_with/img_42.png`, and the notebook contains its rendered figure.

The generation helper demonstrates deterministic random state management, local pretrained model loading, parameterized inference and basic image artifact management. Synthetic images could augment rare defect classes, but this assignment did not retrain the inspector, measure synthetic-data fidelity or test whether synthetic data improved held-out real-world defect detection. Such improvements remain hypotheses.

**Optional denoising timeline.** An end-of-step callback captures selected latent states, divides by the VAE's configured scaling factor, decodes without gradient tracking and postprocesses to PIL. The frames are stored by index and assembled into a 2 × 2 image. This is a newer callback style than the earlier lab's step callback, and demonstrates decoupling intermediate-state capture from the inference loop.

The supplied screenshot shows four progressively developing frames and a completed 50-step progress bar. The uploaded notebook, however, specifies capture indices [0, 10, 20, 30, 50] for 50 steps and contains no saved final timeline cell output. Standard zero-based callback indices would make index 50 invalid; additionally, five frames exceed the fixed four-frame grid. A suitable correction is:

```python
steps = 50
capture_steps = [0, 15, 30, 49]
```

This includes the final denoising step and fits the grid. The corrected execution was not independently confirmed. The saved screenshot and notebook may represent different execution states.

The broader engineering takeaway is to evaluate model predictions, internal representations and generative data sources together while keeping their evidence separate. A model explanation can help investigate shortcuts, and synthetic samples can expand data coverage, but neither substitutes for independent validation on representative real images.

---

Course-based learning record. See the [source and reproducibility notes](README.md#attribution-and-reproducibility) for scope and limitations.
