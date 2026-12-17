"""
Appearance vectors for DeepSORT.

The DeepSORT paper used a small CNN trained for person re-identification.
We use an ImageNet ResNet-18 from torchvision instead, because it installs with the existing dependencies.
It has learned what clothes, textures and colours look like, but it was never taught to tell two people apart, so
DeepSORT results here are a lower bound. A re-identification model such as OSNet is the natural upgrade.
"""

# Import libraries for image processing and data manipulation
import cv2
import numpy as np

# Import PyTorch and torchvision for the ResNet embedder
import torch
import torchvision


class ResNetEmbedder:
    """
    Crop each box, resize it to 128x256 and return a 512-d unit vector.

    Args:
        device: 'cpu', or a CUDA index such as '0'.
        pretrained: Load ImageNet weights (downloads about 45 MB once).
            Tests switch this off so they run offline.
    """

    # Width and height in the order cv2.resize expects; people are tall
    crop_size = (128, 256)

    def __init__(self, device: str = 'cpu', pretrained: bool = True) -> None:

        if pretrained:
            weights = torchvision.models.ResNet18_Weights.DEFAULT
        else:
            weights = None
        model = torchvision.models.resnet18(weights = weights)
        # Drop the classifier and keep the 512-d pooled features
        model.fc = torch.nn.Identity()

        if device == 'cpu':
            self.device = torch.device('cpu')
        else:
            self.device = torch.device(f'cuda:{device}')
        self.model = model.eval().to(self.device)
        self.mean = np.array([0.485, 0.456, 0.406], dtype = np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype = np.float32)
        self._torch = torch

    def __call__(self, image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """
        Embed every box of one frame.

        Args:
            image: BGR uint8 frame of shape (height, width, 3).
            boxes: Array of shape (n, 4) with 0-based x1, y1, x2, y2.

        Returns:
            Array of shape (n, 512) with unit-length rows.
        """

        height, width = image.shape[:2]
        crops = []
        for x1, y1, x2, y2 in boxes:
            # Clip to the image and keep at least one pixel per side.
            x1, x2 = int(max(x1, 0)), int(min(x2, width))
            y1, y2 = int(max(y1, 0)), int(min(y2, height))
            crop = image[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]
            rgb = cv2.resize(crop, self.crop_size)[:, :, ::-1]
            scaled = rgb.astype(np.float32) / 255.0
            crops.append((scaled - self.mean) / self.std)

        batch = self._torch.from_numpy(np.stack(crops).transpose(0, 3, 1, 2))
        with self._torch.inference_mode():
            features = self.model(batch.to(self.device)).cpu().numpy()

        # Unit length turns a dot product into cosine similarity
        norms = np.linalg.norm(features, axis = 1, keepdims = True)
        return features / norms.clip(1e-12)
