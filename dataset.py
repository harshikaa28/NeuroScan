from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

def collect_image_paths(data_dir, class_names):
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {data_dir}. "
            "Put the six class folders inside data/TBI-6000/."
        )
    samples = []
    for label, class_name in enumerate(class_names):
        class_dir = data_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")
        paths = sorted(
            p for p in class_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not paths:
            raise RuntimeError(f"No images found in {class_dir}")
        samples.extend((str(path), label) for path in paths)
    if not samples:
        raise RuntimeError(f"No images found in {data_dir}")
    return samples

class BrainCTDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label
