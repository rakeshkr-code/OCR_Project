# src/training/trainer.py
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path
from tqdm import tqdm
import mlflow
import mlflow.pytorch

class OCRTrainer:
    """Handles training and evaluation for OCR model."""
    
    def __init__(self,
                 model: nn.Module,
                 device: str = 'cuda',
                 learning_rate: float = 0.001):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CTCLoss(blank=0, zero_infinity=True)
        self.optimizer = Adam(model.parameters(), lr=learning_rate)
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, 
            mode='min', 
            factor=0.5, 
            patience=5,
            verbose=True
        )
    
    def train_epoch(self, train_loader) -> float:
        """Train for one epoch with detailed prints."""
        self.model.train()
        total_loss = 0.0

        print(f"\n➡️ Starting training epoch... Total batches: {len(train_loader)}")

        progress_bar = tqdm(train_loader, desc="Training", leave=False)

        for batch_idx, (images, labels, label_lengths) in enumerate(progress_bar):
            images = images.to(self.device)
            labels = labels.to(self.device)

            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)

            # Transpose for CTC: (T, B, num_classes)
            outputs = outputs.permute(1, 0, 2)

            # Sequence lengths
            batch_size = outputs.size(1)
            input_lengths = torch.full(
                size=(batch_size,),
                fill_value=outputs.size(0),
                dtype=torch.long
            )

            # Loss
            loss = self.criterion(outputs, labels, input_lengths, label_lengths)

            # Backward
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
            self.optimizer.step()

            total_loss += loss.item()

            # Update tqdm bar
            progress_bar.set_postfix({'batch_loss': loss.item()})

            # Print every 20 batches
            if batch_idx % 20 == 0:
                print(f"   🟦 Batch {batch_idx}/{len(train_loader)}  Loss: {loss.item():.4f}")

            # Optional: GPU memory usage
            # print(f"GPU memory: {torch.cuda.memory_allocated() / 1024**2:.2f} MB")

        return total_loss / len(train_loader)

    

        
    # def train_epoch(self, train_loader) -> float:
    #     """Train for one epoch."""
    #     self.model.train()
    #     total_loss = 0.0
        
    #     progress_bar = tqdm(train_loader, desc='Training')
        
    #     for images, labels, label_lengths in progress_bar:
    #         images = images.to(self.device)
    #         labels = labels.to(self.device)
            
    #         # Forward pass
    #         self.optimizer.zero_grad()
    #         outputs = self.model(images)  # (B, T, num_classes)
            
    #         # Transpose for CTC: (T, B, num_classes)
    #         outputs = outputs.permute(1, 0, 2)
            
    #         # Calculate sequence lengths (all same after CNN)
    #         batch_size = outputs.size(1)
    #         input_lengths = torch.full(
    #             size=(batch_size,), 
    #             fill_value=outputs.size(0),
    #             dtype=torch.long
    #         )
            
    #         # CTC Loss
    #         loss = self.criterion(outputs, labels, input_lengths, label_lengths)
            
    #         # Backward pass
    #         loss.backward()
    #         torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
    #         self.optimizer.step()
            
    #         total_loss += loss.item()
    #         progress_bar.set_postfix({'loss': loss.item()})
        
    #     return total_loss / len(train_loader)

    def validate(self, val_loader, dataset) -> Tuple[float, float]:
        print(f"\n🔍 Starting validation... Total batches: {len(val_loader)}")
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            for batch_idx, (images, labels, label_lengths) in enumerate(tqdm(val_loader, desc='Validation', leave=False)):
                images = images.to(self.device)
                labels = labels.to(self.device)

                outputs = self.model(images)

                # Loss
                outputs_for_loss = outputs.permute(1, 0, 2)
                input_lengths = torch.full(
                    size=(outputs_for_loss.size(1),),
                    fill_value=outputs_for_loss.size(0),
                    dtype=torch.long
                )
                loss = self.criterion(outputs_for_loss, labels, input_lengths, label_lengths)
                total_loss += loss.item()

                # Decode predictions
                predictions = dataset.decode_predictions(outputs.cpu())

                # Accuracy
                for i, pred in enumerate(predictions):
                    true_label = labels[i][:label_lengths[i]]
                    true_text = ''.join([
                        dataset.idx_to_char[idx.item()] 
                        for idx in true_label 
                        if idx.item() in dataset.idx_to_char
                    ])
                    if pred == true_text:
                        correct += 1
                    total += 1

                if batch_idx % 10 == 0:
                    print(f"   🟩 Valid batch {batch_idx}/{len(val_loader)}")

        avg_loss = total_loss / len(val_loader)
        accuracy = correct / total if total > 0 else 0

        print(f"🔍 Validation complete — Loss: {avg_loss:.4f}, Acc: {accuracy:.4f}")

        return avg_loss, accuracy

    
    # def validate(self, val_loader, dataset) -> Tuple[float, float]:
    #     """Validate the model."""
    #     self.model.eval()
    #     total_loss = 0.0
    #     correct = 0
    #     total = 0
        
    #     with torch.no_grad():
    #         for images, labels, label_lengths in tqdm(val_loader, desc='Validation'):
    #             images = images.to(self.device)
    #             labels = labels.to(self.device)
                
    #             # Forward pass
    #             outputs = self.model(images)
                
    #             # Calculate loss
    #             outputs_for_loss = outputs.permute(1, 0, 2)
    #             input_lengths = torch.full(
    #                 size=(outputs_for_loss.size(1),),
    #                 fill_value=outputs_for_loss.size(0),
    #                 dtype=torch.long
    #             )
    #             loss = self.criterion(outputs_for_loss, labels, input_lengths, label_lengths)
    #             total_loss += loss.item()
                
    #             # Decode predictions
    #             predictions = dataset.decode_predictions(outputs.cpu())
                
    #             # Calculate accuracy
    #             for i, pred in enumerate(predictions):
    #                 true_label = labels[i][:label_lengths[i]]
    #                 true_text = ''.join([dataset.idx_to_char[idx.item()] for idx in true_label if idx.item() in dataset.idx_to_char])
                    
    #                 if pred == true_text:
    #                     correct += 1
    #                 total += 1
        
    #     avg_loss = total_loss / len(val_loader)
    #     accuracy = correct / total if total > 0 else 0
        
    #     return avg_loss, accuracy

    def train(self,
            train_loader,
            val_loader,
            dataset,
            epochs: int = 50,
            checkpoint_dir: str = 'checkpoints',
            log_mlflow: bool = True):

        checkpoint_path = Path(checkpoint_dir)
        checkpoint_path.mkdir(parents=True, exist_ok=True)

        if log_mlflow:
            mlflow.set_experiment("ocr_training")
            mlflow.start_run()
            mlflow.log_params({
                'epochs': epochs,
                'learning_rate': self.optimizer.param_groups[0]['lr'],
                'device': self.device
            })

        best_val_loss = float('inf')

        for epoch in range(epochs):
            print("\n" + "=" * 50)
            print(f"🏁 Epoch {epoch+1}/{epochs}")
            print("=" * 50)

            train_loss = self.train_epoch(train_loader)
            val_loss, val_accuracy = self.validate(val_loader, dataset)

            print(f"\n📊 Epoch {epoch+1} Results:")
            print(f"   🔹 Train Loss: {train_loss:.4f}")
            print(f"   🔹 Val Loss:   {val_loss:.4f}")
            print(f"   🔹 Val Acc:    {val_accuracy:.4f}")

            self.scheduler.step(val_loss)

            if log_mlflow:
                mlflow.log_metrics({
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'val_accuracy': val_accuracy
                }, step=epoch)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                    'val_accuracy': val_accuracy
                }, checkpoint_path / 'best_model.pth')
                print(f"💾 Saved best model (val_loss={val_loss:.4f})")

        if log_mlflow:
            mlflow.pytorch.log_model(self.model, "model")
            mlflow.end_run()

    
    # def train(self,
    #           train_loader,
    #           val_loader,
    #           dataset,
    #           epochs: int = 50,
    #           checkpoint_dir: str = 'checkpoints',
    #           log_mlflow: bool = True):
    #     """Complete training loop."""
        
    #     checkpoint_path = Path(checkpoint_dir)
    #     checkpoint_path.mkdir(parents=True, exist_ok=True)
        
    #     if log_mlflow:
    #         mlflow.set_experiment("ocr_training")
    #         mlflow.start_run()
    #         mlflow.log_params({
    #             'epochs': epochs,
    #             'learning_rate': self.optimizer.param_groups[0]['lr'],
    #             'device': self.device
    #         })
        
    #     best_val_loss = float('inf')
        
    #     for epoch in range(epochs):
    #         print(f'\nEpoch {epoch + 1}/{epochs}')
            
    #         # Train
    #         train_loss = self.train_epoch(train_loader)
            
    #         # Validate
    #         val_loss, val_accuracy = self.validate(val_loader, dataset)
            
    #         print(f'Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy:.4f}')
            
    #         # Learning rate scheduling
    #         self.scheduler.step(val_loss)
            
    #         # Log to MLflow
    #         if log_mlflow:
    #             mlflow.log_metrics({
    #                 'train_loss': train_loss,
    #                 'val_loss': val_loss,
    #                 'val_accuracy': val_accuracy
    #             }, step=epoch)
            
    #         # Save best model
    #         if val_loss < best_val_loss:
    #             best_val_loss = val_loss
    #             torch.save({
    #                 'epoch': epoch,
    #                 'model_state_dict': self.model.state_dict(),
    #                 'optimizer_state_dict': self.optimizer.state_dict(),
    #                 'val_loss': val_loss,
    #                 'val_accuracy': val_accuracy
    #             }, checkpoint_path / 'best_model.pth')
    #             print(f'Saved best model (val_loss: {val_loss:.4f})')
        
    #     if log_mlflow:
    #         mlflow.pytorch.log_model(self.model, "model")
    #         mlflow.end_run()


