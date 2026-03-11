import numpy as np
import random
from PIL import Image

def run_inference(image: Image.Image):
    """
    Simulates a backend PyTorch/TensorFlow model inference.
    
    Args:
        image: PIL Image uploaded by user
        
    Returns:
        prediction (str): "anomaly" or "normal"
        anomaly_score (float): 0.0 to 1.0 confidence score
        heatmap (np.ndarray): 2D array representing heatmap intensities
        bounding_boxes (list): List of [x1, y1, x2, y2] bounding boxes
    """
    width, height = image.size
    
    # Randomly decide if it's an anomaly to simulate detection
    # In a real app, this would be `score = model.predict(image)`
    is_anomaly = random.choice([True, False])
    
    if is_anomaly:
        prediction = "anomaly"
        anomaly_score = random.uniform(0.65, 0.98)
        
        # Generate a fake heatmap centered around a random defect
        center_x = random.randint(int(width * 0.2), int(width * 0.8))
        center_y = random.randint(int(height * 0.2), int(height * 0.8))
        radius_x = random.randint(int(width * 0.1), int(width * 0.3))
        radius_y = random.randint(int(height * 0.1), int(height * 0.3))
        
        Y, X = np.ogrid[:height, :width]
        dist_from_center = np.sqrt(((X - center_x) / radius_x)**2 + ((Y - center_y) / radius_y)**2)
        
        # Create Gaussian-like heatmap
        heatmap = np.exp(-dist_from_center**2)
        # Normalize to 0-255
        heatmap = (heatmap * 255).astype(np.uint8)
        
        # Bounding boxes
        x1 = max(0, center_x - radius_x)
        y1 = max(0, center_y - radius_y)
        x2 = min(width, center_x + radius_x)
        y2 = min(height, center_y + radius_y)
        bounding_boxes = [[x1, y1, x2, y2]]
        
    else:
        prediction = "normal"
        anomaly_score = random.uniform(0.01, 0.25)
        heatmap = np.zeros((height, width), dtype=np.uint8)
        bounding_boxes = []
        
    return prediction, anomaly_score, heatmap, bounding_boxes
