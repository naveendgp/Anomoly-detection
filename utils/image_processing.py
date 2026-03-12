import cv2
import numpy as np
from PIL import Image

def convert_anomaly_map_to_heatmap(amap):
    """
    Converts a 2D float anomaly map into a 0-255 RGB heatmap.
    """
    if amap.max() == amap.min():
        amap_norm = np.zeros_like(amap, dtype=np.uint8)
    else:
        # Normalize between 0 and 1
        amap_norm = (amap - amap.min()) / (amap.max() - amap.min())
        # Scale to 0-255
        amap_norm = (amap_norm * 255).astype(np.uint8)
    
    # Apply colormap (JET is standard for heatmaps)
    heatmap = cv2.applyColorMap(amap_norm, cv2.COLORMAP_JET)
    
    # OpenCV uses BGR, convert to RGB for Steamlit/PIL
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return heatmap_rgb

def overlay_heatmap(original_image, heatmap_rgb, alpha=0.5):
    """
    Overlays a heatmap over the original image.
    original_image: PIL Image or numpy array
    heatmap_rgb: numpy array (RGB) from convert_anomaly_map_to_heatmap
    """
    # Ensure original image is a numpy array in RGB
    if isinstance(original_image, Image.Image):
        orig_arr = np.array(original_image.convert("RGB"))
    else:
        orig_arr = original_image
        
    # Ensure dimensions match
    if orig_arr.shape[:2] != heatmap_rgb.shape[:2]:
        heatmap_rgb = cv2.resize(heatmap_rgb, (orig_arr.shape[1], orig_arr.shape[0]))
        
    # Blend images
    blended = cv2.addWeighted(orig_arr, 1 - alpha, heatmap_rgb, alpha, 0)
    return blended
