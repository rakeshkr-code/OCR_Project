# src/dataset_loader/dataset.py
import torch
from torch.utils.data import Dataset
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List
import random


class OCRDataset(Dataset):
    """PyTorch Dataset for IAM Words OCR training."""
    
    def __init__(self, 
                 data_dir: str,
                 annotations_file: str,
                 img_width: int = 128,
                 img_height: int = 32,
                 max_label_len: int = 25,
                 split: str = 'train',  # 'train', 'val', or 'test'
                 train_split: float = 0.8,
                 val_split: float = 0.1):
        """
        Args:
            data_dir: Path to 'words' folder (e.g., 'data/iam_words/words')
            annotations_file: Path to words.txt (e.g., 'data/iam_words/words_new.txt')
            split: Which split to use ('train', 'val', 'test')
            train_split: Percentage for training (default 80%)
            val_split: Percentage for validation (default 10%, remaining 10% for test)
        """
        self.data_dir = Path(data_dir)
        self.img_width = img_width
        self.img_height = img_height
        self.max_label_len = max_label_len
        self.split = split
        
        # Extended character vocabulary for IAM (includes punctuation)
        self.characters = (
            "abcdefghijklmnopqrstuvwxyz"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "0123456789"
            " !\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
        )
        
        self.char_to_idx = {char: idx + 1 for idx, char in enumerate(self.characters)}
        self.idx_to_char = {idx: char for char, idx in self.char_to_idx.items()}
        self.blank_idx = 0  # CTC blank token
        
        # Load and parse IAM annotations
        self.samples = self._load_iam_annotations(annotations_file, train_split, val_split)
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
    
    def _load_iam_annotations(self, annotations_file: str, train_split: float, val_split: float) -> List[Tuple[str, str]]:
        """Parse IAM words.txt format and split into train/val/test."""
        all_samples = []
        skipped = 0
        
        with open(annotations_file, 'r') as f:
            for line in f:
                # Skip comments and empty lines
                if line.startswith('#') or not line.strip():
                    continue
                
                parts = line.strip().split()
                
                # IAM format: word_id status graylevel x y w h grammatical_tag transcription
                if len(parts) < 9:
                    skipped += 1
                    continue
                
                word_id = parts[0]
                status = parts[1]
                transcription = parts[-1]  # Last field is the word
                
                # Skip bad segmentations
                if status != 'ok':
                    skipped += 1
                    continue
                
                # Build image path from word_id
                # Example: a01-000u-00-00 -> a01/a01-000u/a01-000u-00-00.png
                parts_id = word_id.split('-')
                if len(parts_id) < 2:
                    skipped += 1
                    continue
                
                folder1 = parts_id[0]  # a01
                folder2 = f"{parts_id[0]}-{parts_id[1]}"  # a01-000u
                img_filename = f"{word_id}.png"
                
                img_path = self.data_dir / folder1 / folder2 / img_filename
                
                # Check if image exists
                if not img_path.exists():
                    skipped += 1
                    continue
                
                # Filter out labels with unsupported characters
                valid = True
                for char in transcription:
                    if char not in self.char_to_idx:
                        valid = False
                        break
                
                if valid and len(transcription) <= self.max_label_len:
                    all_samples.append((str(img_path), transcription))
                else:
                    skipped += 1
        
        print(f"Total samples parsed: {len(all_samples)}, Skipped: {skipped}")
        
        # Shuffle with fixed seed for reproducibility
        random.seed(42)
        random.shuffle(all_samples)
        
        # Split into train/val/test
        n_total = len(all_samples)
        n_train = int(n_total * train_split)
        n_val = int(n_total * val_split)
        
        if self.split == 'train':
            return all_samples[:n_train]
        elif self.split == 'val':
            return all_samples[n_train:n_train + n_val]
        else:  # test
            return all_samples[n_train + n_val:]
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        img_path, label = self.samples[idx]
        
        try:
            # Load and preprocess image
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            if img is None:
                # Fallback to first image if current fails
                print(f"Failed to load {img_path}, using fallback")
                img_path, label = self.samples[0]
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            
            # Resize
            img = cv2.resize(img, (self.img_width, self.img_height))
            
            # Normalize to [0, 1]
            img = img.astype(np.float32) / 255.0
            
            # Convert to tensor: (C, H, W)
            img = torch.FloatTensor(img).unsqueeze(0)
            
            # Encode label
            label_encoded = [self.char_to_idx[char] for char in label if char in self.char_to_idx]
            label_encoded = torch.LongTensor(label_encoded)
            label_length = len(label_encoded)
            
            return img, label_encoded, label_length
            
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return first sample as fallback
            return self.__getitem__(0)
    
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
