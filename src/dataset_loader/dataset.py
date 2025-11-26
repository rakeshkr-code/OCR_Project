# src/data/dataset.py
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List

class OCRDataset(Dataset):
    """PyTorch Dataset for OCR training."""
    
    def __init__(self, 
                 data_dir: str,
                 annotations_file: str,
                 img_width: int = 128,
                 img_height: int = 32,
                 max_label_len: int = 16):
        self.data_dir = Path(data_dir)
        self.img_width = img_width
        self.img_height = img_height
        self.max_label_len = max_label_len
        
        # Build character vocabulary
        self.characters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 "
        self.char_to_idx = {char: idx + 1 for idx, char in enumerate(self.characters)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.blank_idx = 0  # CTC blank token
        
        # Load annotations
        self.samples = []
        with open(annotations_file, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    img_path, label = parts
                    self.samples.append((str(self.data_dir / img_path), label))
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        img_path, label = self.samples[idx]
        
        # Load and preprocess image
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (self.img_width, self.img_height))
        img = img.astype(np.float32) / 255.0
        
        # Convert to tensor: (C, H, W)
        img = torch.FloatTensor(img).unsqueeze(0)
        
        # Encode label
        label_encoded = [self.char_to_idx[char] for char in label if char in self.char_to_idx]
        label_encoded = torch.LongTensor(label_encoded)
        label_length = len(label_encoded)
        
        return img, label_encoded, label_length
    
    def decode_predictions(self, predictions: torch.Tensor) -> List[str]:
        """Decode model predictions to text using greedy CTC decoding."""
        decoded_texts = []
        
        for pred in predictions:
            # Get best path (argmax)
            indices = torch.argmax(pred, dim=-1)
            
            # CTC decode: remove blanks and repeated characters
            decoded = []
            prev_idx = -1
            for idx in indices:
                idx = idx.item()
                if idx != self.blank_idx and idx != prev_idx:
                    if idx in self.idx_to_char:
                        decoded.append(self.idx_to_char[idx])
                prev_idx = idx
            
            decoded_texts.append(''.join(decoded))
        
        return decoded_texts


def collate_fn(batch):
    """Custom collate function for variable length sequences."""
    images, labels, label_lengths = zip(*batch)
    
    # Stack images
    images = torch.stack(images, 0)
    
    # Pad labels to same length
    max_label_len = max(label_lengths)
    labels_padded = torch.zeros(len(labels), max_label_len, dtype=torch.long)
    
    for i, label in enumerate(labels):
        labels_padded[i, :len(label)] = label
    
    label_lengths = torch.LongTensor(label_lengths)
    
    return images, labels_padded, label_lengths

