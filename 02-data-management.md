# Data management and reliable datasets

I learned that model quality depends on the way data is represented, split, transformed and delivered to the training loop.

[Documentation index](README.md) · [Portfolio overview](../README.md)

## Module 3 — Data management and reliable datasets

Reliable training begins with correctly specified data rather than model architecture.

- A custom dataset implements initialization, length and indexed retrieval.
- Lazy image loading avoids holding the entire dataset in memory.
- A DataLoader manages shuffling, batching and parallel sample loading.
- Training, validation and test subsets have distinct purposes.
- Augmentation should be applied to training data; deterministic preprocessing is normally preferred for validation.
- Normalization and related learned preprocessing must avoid information leakage.
- Corrupted files, label mappings, inconsistent dimensions and class imbalance need explicit handling.

The Oxford Flowers lab used 8,189 images in 102 categories. The recorded 70/15/15 split contained 5,732 training, 1,228 validation and 1,229 test images. The split was random rather than explicitly stratified. MATLAB label IDs required conversion to zero-based indices. A custom plant dataset exercise reinforced image retrieval, transform selection and integration with loaders.

---

Course-based learning record. See the [source and reproducibility notes](README.md#attribution-and-reproducibility) for scope and limitations.
