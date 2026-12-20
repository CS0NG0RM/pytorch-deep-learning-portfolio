# Data management and reliable datasets

[Back to portfolio overview](README.md)

## Oxford Flowers: preparing image data

In the Flowers-102 lab, I worked with 8,189 images across 102 flower categories. The original MATLAB label file uses one-based class indices, so I subtracted one to make the labels suitable for PyTorch classification.

The lab divided the data into approximately 70% training, 15% validation and 15% test samples. The actual split calculated the validation and test sizes first, then assigned the remaining samples to training:

```python
from torch.utils.data import Dataset, random_split, DataLoader

n = len(dataset)
n_val = int(n * 0.15)
n_test = int(n * 0.15)
n_train = n - n_val - n_test

train, val, test = random_split(dataset, [n_train, n_val, n_test])
```

| Split | Images | Batches (batch size 32) |
|---|---:|---:|
| Training | 5,733 | 180 |
| Validation | 1,228 | 39 |
| Test | 1,228 | 39 |

The split was random rather than stratified, with no explicit generator seed in the split call. These are the lab's own partitions rather than results from the official Flowers-102 split.

### Preprocessing and augmentation

The lab resized images to 256 x 256, cropped the central 224 x 224 region, converted the images to tensors and normalized their RGB channels using the standard ImageNet mean and standard deviation. The training augmentation pipeline added horizontal flips, small rotations and brightness variation before the standard preprocessing steps.

```python
from torchvision import transforms

mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

base_steps = [
    transforms.Resize((256, 256)),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
]

eval_transform = transforms.Compose(base_steps)
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.2),
] + base_steps)
```

The ImageNet normalization values are fixed rather than calculated from the validation or test images. Using the same deterministic preprocessing for validation and test ensures that evaluation inputs do not change randomly each time they are retrieved.

One useful detail was that `random_split` returns subsets referencing the same underlying dataset. It does not create independent copies of the original dataset with their own transforms. The lab used a wrapper around each raw subset to apply the appropriate transform at retrieval time.

```python
class TransformedSubset(Dataset):
    def __init__(self, subset, transform):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        image, label = self.subset[idx]
        return self.transform(image), label

train_data = TransformedSubset(train, train_transform)
val_data = TransformedSubset(val, eval_transform)
test_data = TransformedSubset(test, eval_transform)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
test_loader = DataLoader(test_data, batch_size=32, shuffle=False)
```

This example assumes the original dataset returns untransformed PIL images. Applying transforms only in the wrapper avoids accidentally transforming an image twice. The lab used the default DataLoader worker settings and enabled shuffling only for training.

## Custom plant dataset

The plant assignment involved 3,000 images across 30 classes, including aloe vera, banana, mango, ginger and spinach. Instead of the MATLAB label format used in Flowers-102, this dataset stored image paths and category IDs in `df_labels.csv`, with the category names in `classname.txt`.

The dataset class used indexed image retrieval, converting each image to RGB when it was requested. The following shortened version shows the CSV-backed loading pattern:

```python
import os
import pandas as pd
from PIL import Image

class PlantImages(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.info = pd.read_csv(os.path.join(root, "df_labels.csv"))
        self.transform = transform

    def __len__(self):
        return len(self.info)

    def __getitem__(self, idx):
        row = self.info.iloc[idx]
        path = os.path.join(self.root, row["image:FILE"])
        with Image.open(path) as source:
            image = source.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, int(row["category"])
```

The dataset loads individual images from disk when needed instead of keeping the entire image collection in memory.

The assignment also calculated channel-wise normalization statistics using two passes over the images: one to calculate the mean and another to calculate the squared deviations from that mean. Each channel's statistics were weighted by the number of pixels, rather than averaging each image's standard deviation.

Unlike the fixed ImageNet statistics in the flower lab, these statistics were calculated from the plant dataset before the split. They therefore include images intended for validation and testing.

The deterministic plant preprocessing resized images to 128 x 128, converted them to tensors and applied the calculated normalization statistics. The augmentation exercise added a vertical flip and rotation of up to 15 degrees:

```python
def plant_transforms(mean, std):
    base = [
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]
    evaluation = transforms.Compose(base)
    training = transforms.Compose([
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
    ] + base)
    return evaluation, training
```

I found the contrast between the two datasets useful: the labels, image sizes and normalization values changed, but the same Dataset, transformation and DataLoader concepts applied.

Coursework references: `C1_M3_Lab_data_management.ipynb` and `C1M3_Assignment.ipynb`.

---

[Attribution and reproducibility](README.md#attribution-and-reproducibility)
