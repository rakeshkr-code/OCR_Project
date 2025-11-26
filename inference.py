# Inference script
from src.models.ocr_model import CRNN
from src.dataset_loader.dataset import OCRDataset
from src.inference.predictor import OCRPredictor
import torch

def run_inference():
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Load dataset for decoding
    dataset = OCRDataset(
        data_dir='data/iam_dataset',
        annotations_file='data/test_annotations.txt',
        img_width=128,
        img_height=32
    )
    
    # Load model
    model = CRNN(
        img_height=32,
        img_width=128,
        num_classes=len(dataset.characters),
        lstm_hidden=256,
        lstm_layers=2
    )
    
    checkpoint = torch.load('checkpoints/best_model.pth', map_location=DEVICE)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create predictor
    predictor = OCRPredictor(model, dataset, device=DEVICE)
    
    # Single prediction
    result = predictor.predict_with_confidence('test_image.png')
    print(f"Predicted: {result['text']}")
    print(f"Confidence: {result['confidence']:.4f}")
    
    # Batch prediction
    images = ['img1.png', 'img2.png', 'img3.png']
    predictions = predictor.predict_batch(images)
    
    for img_path, text in zip(images, predictions):
        print(f"{img_path}: {text}")

if __name__ == '__main__':
    run_inference()
