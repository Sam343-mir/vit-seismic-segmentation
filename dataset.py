from pathlib import Path
from typing import Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
 
 
class F3HorizonDataset(Dataset):
    """
    Expected format for every sample:
 
    sample_.npz
        arr_0 : seismic image (H,W)
        arr_1 : binary mask (H,W)
    """
 
    def __init__(self, data_dir: str, image_size=256):
        self.data_dir = Path(data_dir)
        self.files = sorted(self.data_dir.glob("*.npz"))
        self.image_size = image_size
 
        if len(self.files) == 0:
            raise RuntimeError(f"No npz files found in {self.data_dir}")
 
    def __len__(self):
        return len(self.files)
 
    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor]:
 
        sample = np.load(self.files[idx])
 
        image = sample["arr_0"].transpose().astype(np.float32)
        mask = sample["arr_1"].transpose().astype(np.float32)

        image = cv2.resize(image,(self.image_size, self.image_size),
                           interpolation=cv2.INTER_LINEAR
                        )
        mask = cv2.resize(mask, (self.image_size, self.image_size),
                           interpolation=cv2.INTER_NEAREST
                        )
 
        # Normalize if stored as uint8
        if image.max() > 1:
            image /= 255.0
 
        # Binary mask
        mask = (mask > 0).astype(np.float32)
 
        # Add channel dimension
        image = np.expand_dims(image, axis=0)
        mask = np.expand_dims(mask, axis=0)
 
        return (
            torch.from_numpy(image),
            torch.from_numpy(mask),
        )