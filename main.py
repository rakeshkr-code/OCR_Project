from src.dataset_loader.dataset import OCRDataset, collate_fn
from src.models.ocr_model import CRNN
from src.training.trainer import OCRTrainer
import torch
from torch.utils.data import DataLoader

def main():
    # Configuration
    DATA_DIR = 'data/iam_words/words'
    IMG_WIDTH = 128
    IMG_HEIGHT = 32
    BATCH_SIZE = 32
    EPOCHS = 50
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f'Using device: {DEVICE}')
    
    # Create datasets
    train_dataset = OCRDataset(
        data_dir=DATA_DIR,
        annotations_file='data/words_new.txt',
        img_width=IMG_WIDTH,
        img_height=IMG_HEIGHT
    )
    
    val_dataset = OCRDataset(
        data_dir=DATA_DIR,
        annotations_file='data/val_annotations.txt',
        img_width=IMG_WIDTH,
        img_height=IMG_HEIGHT
    )
    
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
    
    print(f'Model parameters: {sum(p.numel() for p in model.parameters()):,}')
    
    # Create trainer and train
    trainer = OCRTrainer(model, device=DEVICE, learning_rate=0.001)
    trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        dataset=train_dataset,
        epochs=EPOCHS,
        log_mlflow=False  # Uncomment to disable MLflow logging
    )
    
    print('Training completed!')

if __name__ == '__main__':
    main()
