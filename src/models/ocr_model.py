# src/models/ocr_model.py
import torch
import torch.nn as nn
from typing import List, Tuple

class CRNN(nn.Module):
    """CNN + LSTM + CTC model for OCR (CRNN architecture)."""
    
    def __init__(self,
                 img_height: int = 32,
                 img_width: int = 128,
                 num_classes: int = 64,
                 lstm_hidden: int = 256,
                 lstm_layers: int = 2,
                 cnn_channels: List[int] = [32, 64, 128, 256]):
        super(CRNN, self).__init__()
        
        self.img_height = img_height
        self.num_classes = num_classes + 1  # +1 for CTC blank
        
        # CNN Feature Extractor
        self.cnn = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 16x64
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 8x32
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),  # 4x32 (vertical pooling only)
            
            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),  # 2x32 (vertical pooling only)
        )
        
        # Calculate CNN output dimensions
        self.cnn_output_height = img_height // 16  # After 4 poolings
        self.cnn_output_width = img_width // 4     # After 2 horizontal poolings
        self.rnn_input_size = 256 * self.cnn_output_height
        
        # Map to RNN
        self.map_to_seq = nn.Linear(self.rnn_input_size, 64)
        
        # RNN layers (Bidirectional LSTM)
        self.rnn = nn.LSTM(
            input_size=64,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            bidirectional=True,
            dropout=0.25 if lstm_layers > 1 else 0,
            batch_first=True
        )
        
        # Output layer
        self.fc = nn.Linear(lstm_hidden * 2, self.num_classes)  # *2 for bidirectional
        
    def forward(self, x):
        # CNN feature extraction
        conv_features = self.cnn(x)  # (B, C, H, W)
        
        # Reshape for RNN: (B, W, C*H)
        batch_size = conv_features.size(0)
        conv_features = conv_features.permute(0, 3, 1, 2)  # (B, W, C, H)
        conv_features = conv_features.reshape(batch_size, -1, self.rnn_input_size)  # (B, W, C*H)
        
        # Map to sequence
        seq_features = self.map_to_seq(conv_features)  # (B, W, 64)
        
        # RNN
        rnn_output, _ = self.rnn(seq_features)  # (B, W, lstm_hidden*2)
        
        # Output layer
        output = self.fc(rnn_output)  # (B, W, num_classes)
        
        # Log softmax for CTC loss
        output = torch.nn.functional.log_softmax(output, dim=2)
        
        return output

