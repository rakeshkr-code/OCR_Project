# inference.py
from src.models.ocr_model import CRNN
from src.dataset_loader.dataset import OCRDataset
from src.inference.predictor import OCRPredictor
import torch
from pathlib import Path


def run_inference():
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"Running inference on {DEVICE}")
    
    # Load dataset for character decoding (vocab)
    dataset = OCRDataset(
        data_dir='data/iam_words/words',
        annotations_file='data/iam_words/words_new.txt',
        img_width=128,
        img_height=32,
        split='test'  # Doesn't matter, we just need the vocab
    )
    
    # Load model
    model = CRNN(
        img_height=32,
        img_width=128,
        num_classes=len(dataset.characters),
        lstm_hidden=256,
        lstm_layers=2
    )
    
    # Load checkpoint
    checkpoint_path = Path('checkpoints/best_model.pth')
    if not checkpoint_path.exists():
        print(f"Checkpoint not found at {checkpoint_path}")
        return
    
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"Loaded model from epoch {checkpoint['epoch']}")
    print(f"   Val Loss: {checkpoint['val_loss']:.4f}")
    print(f"   Val Accuracy: {checkpoint['val_accuracy']:.4f}")
    
    # Create predictor
    predictor = OCRPredictor(model, dataset, device=DEVICE)
    
    # Example: Single image prediction
    # test_image = 'data/iam_words/words/a01/a01-000u/a01-000u-00-00.png'
    test_image = 'data/ocr-test-3.png'
    
    if Path(test_image).exists():
        result = predictor.predict_with_confidence(test_image)
        print(f"Single Image Prediction:")
        print(f"   Image: {test_image}")
        print(f"   Predicted: '{result['text']}'")
        print(f"   Confidence: {result['confidence']:.4f}")
    else:
        print(f"Test image not found: {test_image}")
    
    # Example: Batch prediction
    print(f"Batch Prediction:")
    test_images = [
        'data/iam_words/words/a01/a01-000u/a01-000u-00-00.png',
        'data/iam_words/words/a01/a01-000u/a01-000u-00-01.png',
        'data/iam_words/words/a01/a01-000u/a01-000u-00-02.png',
    ]
    
    # Filter existing images
    existing_images = [img for img in test_images if Path(img).exists()]
    
    if existing_images:
        predictions = predictor.predict_batch(existing_images)
        
        for img_path, text in zip(existing_images, predictions):
            print(f"   {Path(img_path).name}: '{text}'")
    else:
        print("No test images found")


if __name__ == '__main__':
    run_inference()
