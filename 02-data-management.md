# Data management and reliable datasets

I learned that model quality depends on the way data is represented, split, transformed and delivered to the training loop.

[Back to portfolio overview](README.md)

## Data management and reliable datasets

Reliable training begins with correctly specified data rather than model architecture.

- A custom dataset implements initialization, length and indexed retrieval.
- Lazy image loading avoids holding the entire dataset in memory.
- A DataLoader manages shuffling, batching and parallel sample loading.
- Training, validation and test subsets have distinct purposes.
- Augmentation should be applied to training data; deterministic preprocessing is normally preferred for validation.
- Normalization and related learned preprocessing must avoid information leakage.
- Corrupted files, label mappings, inconsistent dimensions and class imbalance need explicit handling.

The Oxford Flowers lab used 8,189 images in 102 categories. The recorded 70/15/15 split contained 5,732 training, 1,228 validation and 1,229 test images. The split was random rather than explicitly stratified. MATLAB label IDs required conversion to zero-based indices. A custom plant dataset exercise reinforced image retrieval, transform selection and integration with loaders.
### Custom datasets and data loaders

The flower and plant exercises involved loading images on demand rather than loading the full image collection into memory. A compact version of that dataset interface is:

```python
from PIL import Image
from torch.utils.data import Dataset, DataLoader

class LabeledImages(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as image:
            return self.transform(image.convert("RGB")), label

train_data = LabeledImages(train_samples, train_transform)
val_data = LabeledImages(val_samples, eval_transform)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
```

The sample lists contain image paths and zero-based labels from separate splits. Keeping the transforms attached to each dataset lets me augment training images without accidentally introducing randomness into validation.


---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
