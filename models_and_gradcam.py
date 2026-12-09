"""
FloraVision AI - Transfer Learning Model Mimarileri ve Grad-CAM Görsel Açıklanabilirlik Motoru
Desteklenen Pretrained Modeller:
  1. EfficientNet-B0 (Ana Model - Compound Scaling & MBConv + Squeeze-and-Excitation)
  2. MobileNetV3-Large (Hafif Mobil Mimari Karşılaştırması)
  3. ResNet50 (Derin Artık Bağlantılı Mimari Karşılaştırması)
"""

import os
from pathlib import Path
import time

_BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("TORCH_HOME", str(_BASE_DIR / ".torch_cache"))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/floravision_mpl")

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224


def get_transforms():
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.72, 1.0), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    display_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
    ])
    return train_tf, eval_tf, display_tf


def _make_custom_head(in_features: int, num_classes: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Dropout(p=0.35),
        nn.Linear(in_features, 256),
        nn.BatchNorm1d(256),
        nn.SiLU(inplace=True),
        nn.Dropout(p=0.20),
        nn.Linear(256, num_classes),
    )


def build_transfer_model(arch: str = "efficientnet_b0", num_classes: int = 5, pretrained: bool = True):
    """ImageNet ağırlıklı hazır modeli yükler ve özel botanik sınıflandırma başlığını ekler."""
    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = _make_custom_head(in_features, num_classes)
    elif arch == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_features = model.classifier[0].in_features
        model.classifier = _make_custom_head(in_features, num_classes)
    elif arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = _make_custom_head(in_features, num_classes)
    else:
        raise ValueError(f"Desteklenmeyen mimari: {arch}")

    return model


def set_transfer_learning_stage(model: nn.Module, arch: str, stage: int):
    """
    stage=1 (Feature Extraction): Tüm pretrained omurga dondurulur, yalnızca yeni sınıflandırıcı eğitilir.
    stage=2 (Fine-Tuning): Üst seviye semantik konvolüsyon blokları açılarak bitki dokularına ince ayar yapılır.
    """
    for param in model.parameters():
        param.requires_grad = False

    if arch in ("efficientnet_b0", "mobilenet_v3_large"):
        for param in model.classifier.parameters():
            param.requires_grad = True
        if stage == 2:
            for block in model.features[-4:]:
                for param in block.parameters():
                    param.requires_grad = True
    elif arch == "resnet50":
        for param in model.fc.parameters():
            param.requires_grad = True
        if stage == 2:
            for layer in (model.layer3, model.layer4):
                for param in layer.parameters():
                    param.requires_grad = True


def get_target_conv_layer(model: nn.Module, arch: str) -> nn.Module:
    if arch in ("efficientnet_b0", "mobilenet_v3_large"):
        return model.features[-1]
    elif arch == "resnet50":
        return model.layer4[-1]
    raise ValueError(f"Desteklenmeyen mimari: {arch}")


def extract_penultimate_features(model: nn.Module, arch: str, x: torch.Tensor) -> torch.Tensor:
    """t-SNE görselleştirmesi için sınıflandırıcı öncesi gömme (embedding) vektörlerini çıkarır."""
    if arch in ("efficientnet_b0", "mobilenet_v3_large"):
        feat = model.features(x)
        feat = model.avgpool(feat)
        feat = torch.flatten(feat, 1)
        return feat
    elif arch == "resnet50":
        x = model.conv1(x)
        x = model.bn1(x)
        x = model.relu(x)
        x = model.maxpool(x)
        x = model.layer1(x)
        x = model.layer2(x)
        x = model.layer3(x)
        x = model.layer4(x)
        x = model.avgpool(x)
        return torch.flatten(x, 1)
    raise ValueError(arch)


class GradCAM:
    """Son konvolüsyonel katman aktivasyonlarından Grad-CAM dikkat ısı haritası üretir."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def remove_hooks(self):
        self._fwd_hook.remove()
        self._bwd_hook.remove()

    def generate(self, input_tensor: torch.Tensor, target_class: int | None = None):
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)

        if target_class is None:
            target_class = int(probs.argmax(dim=1).item())

        score = logits[0, target_class]
        score.backward()

        # Global Average Pooling over spatial dimensions of gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # [1, C, 1, 1]
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # [1, 1, H, W]
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        cam_np = cam[0, 0].cpu().numpy()
        cam_min, cam_max = cam_np.min(), cam_np.max()
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        return cam_np, probs[0].detach().cpu().numpy(), target_class


def overlay_gradcam_on_image(pil_img: Image.Image, cam_map: np.ndarray, alpha: float = 0.48) -> Image.Image:
    """224x224 kırpılmış RGB görüntü üzerine turbo ısı haritası bindirir."""
    base_rgb = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    if base_rgb.shape[:2] != cam_map.shape[:2]:
        pil_resized = pil_img.convert("RGB").resize((cam_map.shape[1], cam_map.shape[0]), Image.Resampling.BILINEAR)
        base_rgb = np.asarray(pil_resized, dtype=np.float32) / 255.0

    heatmap_rgba = matplotlib.colormaps["jet"](cam_map)
    heatmap_rgb = heatmap_rgba[..., :3]

    # Yalnızca dikkat yoğunluğunun yüksek olduğu bölgeleri daha parlak vurgula
    dynamic_alpha = alpha * (0.35 + 0.65 * cam_map[..., None])
    blended = (1.0 - dynamic_alpha) * base_rgb + dynamic_alpha * heatmap_rgb
    blended = np.clip(blended * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def predict_single_image(model: nn.Module, arch: str, pil_img: Image.Image, device: torch.device):
    """Tek bir PIL görüntüsü için tahmin, olasılık dağılımı, süre (ms) ve Grad-CAM görsellerini döndürür."""
    _, eval_tf, display_tf = get_transforms()
    img_rgb = pil_img.convert("RGB")
    cropped_pil = display_tf(img_rgb)
    input_tensor = eval_tf(img_rgb).unsqueeze(0).to(device)

    target_layer = get_target_conv_layer(model, arch)
    gradcam = GradCAM(model, target_layer)
    t0 = time.perf_counter()
    try:
        cam_map, probs, pred_idx = gradcam.generate(input_tensor)
    finally:
        gradcam.remove_hooks()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    overlay_pil = overlay_gradcam_on_image(cropped_pil, cam_map)
    return {
        "pred_idx": pred_idx,
        "probs": probs.tolist(),
        "inference_ms": round(elapsed_ms, 2),
        "cropped_pil": cropped_pil,
        "overlay_pil": overlay_pil,
        "cam_map": cam_map,
    }
