# main.py
from src.dataset_loader.dataset import OCRDataset, collate_fn
from src.models.ocr_model import CRNN
from src.training.trainer import OCRTrainer
import torch
from torch.utils.data import DataLoader


def main():
    # Configuration
    DATA_DIR = 'data/iam_words/words'
    ANNOTATIONS_FILE = 'data/iam_words/words_new.txt'
    IMG_WIDTH = 128
    IMG_HEIGHT = 32
    BATCH_SIZE = 32
    EPOCHS = 50
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f'Using device: {DEVICE}')
    print("=" * 60)
    
    # Create datasets with automatic train/val/test split
    train_dataset = OCRDataset(
        data_dir=DATA_DIR,
        annotations_file=ANNOTATIONS_FILE,
        img_width=IMG_WIDTH,
        img_height=IMG_HEIGHT,
        split='train',  # 80% for training
        train_split=0.8,
        val_split=0.1
    )
    
    val_dataset = OCRDataset(
        data_dir=DATA_DIR,
        annotations_file=ANNOTATIONS_FILE,
        img_width=IMG_WIDTH,
        img_height=IMG_HEIGHT,
        split='val',  # 10% for validation
        train_split=0.8,
        val_split=0.1
    )
    
    test_dataset = OCRDataset(
        data_dir=DATA_DIR,
        annotations_file=ANNOTATIONS_FILE,
        img_width=IMG_WIDTH,
        img_height=IMG_HEIGHT,
        split='test',  # 10% for testing
        train_split=0.8,
        val_split=0.1
    )
    
    print(f"Dataset sizes:")
    print(f"   Train: {len(train_dataset)}")
    print(f"   Val:   {len(val_dataset)}")
    print(f"   Test:  {len(test_dataset)}")
    print(f"   Vocab size: {len(train_dataset.characters)}")
    print("=" * 60)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True if DEVICE == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True if DEVICE == 'cuda' else False
    )
    
    # Create model
    model = CRNN(
        img_height=IMG_HEIGHT,
        img_width=IMG_WIDTH,
        num_classes=len(train_dataset.characters),
        lstm_hidden=256,
        lstm_layers=2
    )
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model Info:")
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print("=" * 60)
    
    # Create trainer and train
    trainer = OCRTrainer(model, device=DEVICE, learning_rate=0.001)
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        dataset=train_dataset,
        epochs=EPOCHS,
        log_mlflow=False  # Set to True to enable MLflow logging
    )
    
    print('Training completed!')
    
    # Optional: Evaluate on test set
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn,
        pin_memory=True if DEVICE == 'cuda' else False
    )
    
    print("Evaluating on test set...")
    test_loss, test_acc = trainer.validate(test_loader, test_dataset)
    print(f"Test Results: Loss={test_loss:.4f}, Accuracy={test_acc:.4f}")


if __name__ == '__main__':
    main()
