import cv2
import numpy as np

def apply_heatmap_overlay(original_image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5):
    """
    Applies a JET colormap heatmap over the original image.
    
    Args:
        original_image: RGB numpy array
        heatmap: 2D grayscale numpy array (0-255)
        alpha: Opacity of the heatmap
        
    Returns:
        RGB numpy array with heatmap overlay
    """
    # Create colored heatmap using cv2.applyColorMap
    colored_heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    
    # OpenCV uses BGR by default, convert to RGB
    colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)
    
    # Only overlay where heatmap intensity is somewhat high to keep background clear
    mask = heatmap > 50
    
    overlay = original_image.copy()
    
    # Blend images
    overlay[mask] = cv2.addWeighted(original_image[mask], 1 - alpha, colored_heatmap[mask], alpha, 0)
    
    return overlay

def draw_bounding_boxes(image: np.ndarray, boxes: list, color: tuple = (255, 0, 0), thickness: int = 3):
    """
    Draws rectangular bounding boxes on the image.
    
    Args:
        image: RGB numpy array
        boxes: List of [x1, y1, x2, y2] coords
        color: RGB tuple for box color
        thickness: Line thickness
        
    Returns:
        RGB numpy array with bounding boxes drawn
    """
    result = image.copy()
    for box in boxes:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)
    return result
