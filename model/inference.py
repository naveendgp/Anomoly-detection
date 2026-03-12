import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import numpy as np
import streamlit as st
from pathlib import Path
from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights

from utils.image_processing import convert_anomaly_map_to_heatmap, overlay_heatmap

# 1. Define Model Architecture exactly as in the notebook
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None

def grad_reverse(x, lambd=1.0):
    return GradReverse.apply(x, lambd)

class FrozenResNetFeature(nn.Module):
    def __init__(self):
        super().__init__()
        m = resnet50(weights=ResNet50_Weights.DEFAULT)
        for p in m.parameters():
            p.requires_grad = False

        self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
        self.layer1 = m.layer1
        self.layer2 = m.layer2
        self.layer3 = m.layer3

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        f2 = self.layer2(x)        # [B,512,28,28]
        f3 = self.layer3(f2)       # [B,1024,14,14]
        # upsample f3 to 28x28 then concat => patch grid 28x28
        f3u = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        feat = torch.cat([f2, f3u], dim=1)  # [B,1536,28,28]
        return feat

class Adapter(nn.Module):
    def __init__(self, in_ch=1536, out_ch=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1),
            nn.GroupNorm(16, out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(16, out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)

class DomainClassifier(nn.Module):
    def __init__(self, feat_ch=512):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feat_ch, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 2)
        )
    def forward(self, x):
        return self.mlp(x)

class GeneralistDGModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = FrozenResNetFeature()
        self.adapter = Adapter(in_ch=1536, out_ch=512)
        self.domain_clf = DomainClassifier(feat_ch=512)

    def forward_features(self, x):
        with torch.no_grad():
            f = self.backbone(x)
        z = self.adapter(f)  # [B,512,28,28]
        return z

    def forward_domain(self, z, grl_lambda=1.0):
        # domain classifier on global pooled features
        g = z.mean(dim=(-1, -2))           # [B,512]
        g = grad_reverse(g, grl_lambda)
        logits = self.domain_clf(g)        # [B,2]
        return logits


# 2. Nearest Neighbor Distance Helper
def nn_errors(patches, memory, k=3, chunk=4096):
    errs = []
    memory = memory.float()
    for i in range(0, patches.size(0), chunk):
        p = patches[i:i+chunk].float()
        d = torch.cdist(p, memory)
        vals, _ = torch.topk(d, k=k, dim=1, largest=False)
        errs.append(vals.mean(dim=1))
    return torch.cat(errs)

def image_score_from_map(amap, topk_ratio=0.03):
    flat = amap.reshape(-1)
    k = max(1, int(len(flat) * topk_ratio))
    topk = np.partition(flat, -k)[-k:]
    return float(topk.mean())

# 3. Model Loading & Preprocessing
IMG_SIZE = 224

# Setup exact preprocessing from the notebook
preprocessing_pipeline = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor()
])

@st.cache_resource
def load_model():
    """
    Loads the model and memory bank from checkpoints only once on startup.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading anomaly detection model on {device}")
    
    adapter_path = Path("checkpoints/dg_adapter.pt")
    memory_path = Path("checkpoints/global_memory.pt")
    
    if not adapter_path.exists() or not memory_path.exists():
        raise FileNotFoundError("Model checkpoints not found in checkpoints/ directory.")
        
    # Initialize architecture
    model = GeneralistDGModel().to(device)
    
    # Load Weights
    ckpt = torch.load(adapter_path, map_location=device, weights_only=True)
    model.adapter.load_state_dict(ckpt["adapter"])
    model.domain_clf.load_state_dict(ckpt["domain_clf"])
    
    model.eval()
    
    # Load Global Memory
    global_memory = torch.load(memory_path, map_location=device, weights_only=True)
    
    # Pre-calculated threshold logic
    # In a full run, calibrate_threshold is called by the user based on "product memory",
    # but since this app takes an arbitrary image, we fall back to a reasonable global threshold
    # The default value should ideally be derived dynamically, but we set a default to prevent crash
    DEFAULT_THRESHOLD = 15.0  # Just a placeholder hardcoded threshold
    
    return model, global_memory, device, DEFAULT_THRESHOLD


def run_inference(image):
    """
    Runs the full inference pipeline on an uploaded image.
    Expects PIL format.
    """
    try:
        model, global_memory, device, threshold = load_model()
    except Exception as e:
        st.error(f"Failed to load model checkpoints: {e}")
        return None, None, None, None, None
        
    start_time = time.time()
    
    # 1. Preprocess
    img_rgb = image.convert("RGB")
    # T.ToTensor returns values in [0.0, 1.0], same as notebook
    x = preprocessing_pipeline(img_rgb).unsqueeze(0).to(device)
    
    # 2. Extract Features
    with torch.no_grad():
        z = model.forward_features(x)
        
    B, C, H, W = z.shape
    patches = z.permute(0,2,3,1).reshape(-1, C).cpu()
    
    # Normalize features according to new methodology
    patches = F.normalize(patches, p=2, dim=1)
    
    # 3. Compute Distance to Memory (Anomaly Map Calculation)
    global_memory_cpu = global_memory.cpu() # ensure memory is on cpu for cdist to match patches
    global_memory_cpu = F.normalize(global_memory_cpu, p=2, dim=1)
    
    err = nn_errors(patches, global_memory_cpu, k=3)
    amap = err.reshape(H, W).numpy()
    
    # 4. Upsample the anomaly map to image size (224)
    amap_up = torch.tensor(amap).unsqueeze(0).unsqueeze(0)
    amap_up = F.interpolate(
        amap_up,
        size=(IMG_SIZE, IMG_SIZE),
        mode="bilinear",
        align_corners=False
    ).squeeze().numpy()
    
    # 5. Score Generation & Prediction (using amap_up instead of amap)
    score = image_score_from_map(amap_up, topk_ratio=0.03)
    prediction = "anomaly" if score > threshold else "normal"
    
    # 6. Create Visuals
    # Generate Heatmap image array from anomaly map
    heatmap_rgb = convert_anomaly_map_to_heatmap(amap_up)
    
    # Resize original image to fit the generated heatmap for overlay
    resized_original = img_rgb.resize((IMG_SIZE, IMG_SIZE))
    
    # Composite overlay
    processed_image_rgb = overlay_heatmap(resized_original, heatmap_rgb, alpha=0.5)
    
    # Convert numpy arrays back to PIL for output display
    heatmap_img = Image.fromarray(heatmap_rgb)
    processed_img = Image.fromarray(processed_image_rgb)
    
    inference_time = time.time() - start_time
    
    return prediction, score, heatmap_img, processed_img, inference_time
