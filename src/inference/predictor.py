# src/inference/predictor.py
import torch
import cv2
import numpy as np
from typing import List, Union
from pathlib import Path

class OCRPredictor:
    """Handles inference for trained OCR model."""
    
    def __init__(self, model, dataset, device='cuda'):
        self.model = model.to(device)
        self.model.eval()
        self.dataset = dataset
        self.device = device
    
    def preprocess_image(self, img_path: Union[str, Path]) -> torch.Tensor:
        """Preprocess single image for inference."""
        img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (self.dataset.img_width, self.dataset.img_height))
        img = img.astype(np.float32) / 255.0
        img = torch.FloatTensor(img).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        return img
    
    def predict(self, img_path: Union[str, Path]) -> str:
        """Predict text from single image."""
        img = self.preprocess_image(img_path).to(self.device)
        
        with torch.no_grad():
            output = self.model(img)  # (1, T, num_classes)
        
        predictions = self.dataset.decode_predictions(output.cpu())
        return predictions[0]
    
    def predict_batch(self, img_paths: List[Union[str, Path]]) -> List[str]:
        """Predict text from multiple images."""
        images = torch.cat([self.preprocess_image(path) for path in img_paths], dim=0)
        images = images.to(self.device)
        
        with torch.no_grad():
            outputs = self.model(images)
        
        predictions = self.dataset.decode_predictions(outputs.cpu())
        return predictions
    
    def predict_with_confidence(self, img_path: Union[str, Path]) -> dict:
        """Predict with confidence score."""
        img = self.preprocess_image(img_path).to(self.device)
        
        with torch.no_grad():
            output = self.model(img)[0]  # (T, num_classes)
        
        # Calculate confidence
        probabilities = torch.exp(output)  # Convert log_softmax to probs
        max_probs, _ = torch.max(probabilities, dim=1)
        confidence = torch.mean(max_probs).item()
        
        text = self.dataset.decode_predictions(output.unsqueeze(0).cpu())[0]
        
        return {
            'text': text,
            'confidence': confidence
        }


