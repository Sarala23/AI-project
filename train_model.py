import os
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
from models.cnn_model import SkinCancerCNN
import csv
import random
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.cuda.amp import autocast, GradScaler

# Constants
BATCH_SIZE = 4  # Further reduced batch size for small datasets
NUM_EPOCHS = 100  # Increased epochs
LEARNING_RATE = 0.00001  # Reduced learning rate
IMAGE_SIZE = 224
NUM_WORKERS = 4
CHECKPOINT_DIR = 'models'
PROCESSED_CSV = 'data/processed_dataset/processed_dataset.csv'
CLASS_MAPPING_CSV = 'data/processed_dataset/class_mapping.csv'
IMAGE_DIR = 'data/all_images'
BALANCED_DIR = 'data/balanced_dataset'
BALANCED_CSV = os.path.join(BALANCED_DIR, 'balanced_dataset.csv')

# Training parameters
PATIENCE = 10  # Increased patience
MIN_DELTA = 0.0001  # Reduced minimum delta
MIXUP_ALPHA = 0.1  # Reduced mixup alpha
LABEL_SMOOTHING = 0.05  # Reduced label smoothing
NUM_MODELS = 1  # Reduced to single model for small dataset

# Create checkpoint directory if it doesn't exist
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Define the dataset
class SkinCancerDataset(Dataset):
    def __init__(self, csv_file, img_dir, transform=None, use_one_hot=True):
        self.data_frame = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        self.use_one_hot = use_one_hot
        
        # Debug: Print the first few rows of the dataset
        print("\nFirst 5 rows of the dataset:")
        print(self.data_frame.head())
        
        # If image path is not already a full path, prepare it
        self.image_path_is_full = False
        if 'image_path' in self.data_frame.columns:
            # Check if the image_path is a full path or just the image name
            first_path = str(self.data_frame['image_path'].iloc[0])
            if os.path.dirname(first_path):
                self.image_path_is_full = True
        
        # Use diagnosis column for labels
        if 'diagnosis' in self.data_frame.columns:
            self.label_column = 'diagnosis'
            # Get unique diagnoses and sort them
            self.classes = sorted(self.data_frame['diagnosis'].dropna().unique())
            print(f"\nFound {len(self.classes)} unique diagnoses:")
            for i, diagnosis in enumerate(self.classes):
                print(f"{i}: {diagnosis}")
        else:
            raise ValueError("No diagnosis column found in the dataset")
        
        # Create class to index mapping
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        
        print(f"\nClass to index mapping: {self.class_to_idx}")
        
        # Load class mapping if available
        if os.path.exists(CLASS_MAPPING_CSV):
            try:
                self.class_mapping_df = pd.read_csv(CLASS_MAPPING_CSV)
                print(f"Loaded class mapping from {CLASS_MAPPING_CSV}")
                print(f"Class mapping content:\n{self.class_mapping_df}")
            except Exception as e:
                print(f"Error loading class mapping: {str(e)}")
                self.class_mapping_df = None
        else:
            self.class_mapping_df = None
    
    def __len__(self):
        return len(self.data_frame)
    
    def __getitem__(self, idx):
        row = self.data_frame.iloc[idx]
        
        # Get image path
        if 'image_path' in self.data_frame.columns:
            if self.image_path_is_full:
                img_path = row['image_path']
            else:
                img_path = os.path.join(self.img_dir, row['image_path'])
        elif 'isic_id' in self.data_frame.columns:
            img_path = os.path.join(self.img_dir, f"{row['isic_id']}.jpg")
        else:
            raise ValueError("No image path or isic_id column found in the dataset CSV")
        
        # Load the image
        try:
            image = Image.open(img_path).convert('RGB')
        except FileNotFoundError:
            print(f"Image not found: {img_path}")
            # If image not found, return a blank image
            image = Image.new('RGB', (IMAGE_SIZE, IMAGE_SIZE), color='black')
        
        # Apply transformations
        if self.transform:
            image = self.transform(image)
        
        # Get label
        label_str = row[self.label_column]
        if pd.isna(label_str):
            # Handle NaN values by using a default class (first class)
            label_idx = 0
        else:
            label_idx = self.class_to_idx[label_str]
        
        if self.use_one_hot:
            # Convert to one-hot encoding
            label = torch.zeros(len(self.classes))
            label[label_idx] = 1
        else:
            # Use class index directly
            label = label_idx
        
        return image, label

# Print information about the CSV file
def analyze_csv(csv_path):
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        return
    
    try:
        df = pd.read_csv(csv_path)
        print(f"\nAnalyzing CSV file: {csv_path}")
        print(f"Number of rows: {len(df)}")
        print(f"Columns: {list(df.columns)}")
        
        # Check diagnosis distribution
        if 'diagnosis' in df.columns:
            print("\nDiagnosis distribution:")
            counts = df['diagnosis'].value_counts()
            total = len(df)
            for label, count in counts.items():
                print(f"{label}: {count} images ({count/total*100:.2f}%)")
        
    except Exception as e:
        print(f"Error analyzing CSV: {str(e)}")
        import traceback
        traceback.print_exc()

def calculate_class_weights(dataset):
    """Calculate class weights for imbalanced dataset"""
    # Count occurrences of each class
    class_counts = torch.zeros(len(dataset.classes))
    for _, label in dataset:
        if isinstance(label, torch.Tensor):  # One-hot encoded
            class_idx = torch.argmax(label).item()
        else:  # Single label
            class_idx = label
        class_counts[class_idx] += 1
    
    # Calculate weights
    total_samples = len(dataset)
    class_weights = total_samples / (len(class_counts) * class_counts)
    class_weights = class_weights / class_weights.sum()  # Normalize
    
    print(f"Class weights: {class_weights}")
    return class_weights

class Mixup:
    def __init__(self, alpha=0.2):
        self.alpha = alpha
        
    def __call__(self, batch):
        images, labels = batch
        batch_size = images.size(0)
        
        # Generate random mixing coefficients
        lam = np.random.beta(self.alpha, self.alpha)
        rand_index = torch.randperm(batch_size)
        
        # Mix images
        mixed_images = lam * images + (1 - lam) * images[rand_index]
        
        # Mix labels
        mixed_labels = lam * labels + (1 - lam) * labels[rand_index]
        
        return mixed_images, mixed_labels

# Data transformations with more augmentation
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),  # Reduced rotation
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),  # Reduced jitter
    transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),  # Reduced translation
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.9, 1.0)),  # Reduced crop range
    transforms.RandomAutocontrast(),
    transforms.RandomAdjustSharpness(sharpness_factor=1.5),  # Reduced sharpness
    transforms.GaussianBlur(kernel_size=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Test-time augmentation
tta_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(30),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
        
    def forward(self, x, target):
        confidence = 1. - self.smoothing
        logprobs = torch.nn.functional.log_softmax(x, dim=-1)
        
        # Handle both one-hot and integer labels
        if target.dim() > 1:  # One-hot encoded
            target = torch.argmax(target, dim=1)
        
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()

def train(use_balanced_dataset=True, use_one_hot=True):
    # Set device - prioritize GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Initialize gradient scaler for mixed precision training
    scaler = torch.amp.GradScaler('cuda')
    
    # Determine which dataset to use
    if use_balanced_dataset:
        dataset_csv = BALANCED_CSV
        images_dir = IMAGE_DIR
        print("\nUsing balanced dataset for training")
    else:
        dataset_csv = PROCESSED_CSV
        images_dir = IMAGE_DIR
        print("\nUsing original dataset for training")
    
    try:
        # Analyze CSV file
        analyze_csv(dataset_csv)
        
        # Load dataset
        print("\nLoading dataset...")
        full_dataset = SkinCancerDataset(
            dataset_csv, 
            images_dir,
            transform=train_transform,
            use_one_hot=use_one_hot
        )
        
        # Print dataset info
        print(f"Dataset size: {len(full_dataset)}")
        
        # Adjust batch size if dataset is too small
        effective_batch_size = min(BATCH_SIZE, len(full_dataset))
        if effective_batch_size != BATCH_SIZE:
            print(f"\nWarning: Dataset size ({len(full_dataset)}) is smaller than batch size ({BATCH_SIZE})")
            print(f"Adjusting batch size to {effective_batch_size}")
        
        # Calculate class weights
        class_weights = calculate_class_weights(full_dataset)
        class_weights = class_weights.to(device)
        
        # Split dataset
        train_size = int(0.8 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        
        # Ensure minimum sizes for train and validation sets
        if train_size < 2:
            train_size = 2
            val_size = len(full_dataset) - train_size
            print(f"\nWarning: Training set too small, adjusting to minimum size of 2")
        
        if val_size < 1:
            val_size = 1
            train_size = len(full_dataset) - val_size
            print(f"\nWarning: Validation set too small, adjusting to minimum size of 1")
        
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=effective_batch_size,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=effective_batch_size,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True
        )
        
        print(f"\nTraining set size: {len(train_dataset)}")
        print(f"Validation set size: {len(val_dataset)}")
        print(f"Effective batch size: {effective_batch_size}")
        
        # Initialize mixup
        mixup = Mixup(alpha=MIXUP_ALPHA)
        
        # Train model
        print(f"\nTraining model")
        
        # Initialize model with correct number of classes
        num_classes = len(full_dataset.classes)
        model = SkinCancerCNN(num_classes=num_classes)
        model = model.to(device)
        
        # Define loss function with label smoothing
        criterion = LabelSmoothingCrossEntropy(smoothing=LABEL_SMOOTHING)
        
        # Define optimizer with weight decay
        optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.001)
        
        # Learning rate scheduler
        scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        train_losses = []
        val_losses = []
        train_accuracies = []
        val_accuracies = []
        
        for epoch in range(NUM_EPOCHS):
            # Training phase
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            
            # Skip training if no training data
            if len(train_loader) == 0:
                print("Warning: No training data available")
                break
            
            for images, labels in tqdm(train_loader, desc=f'Epoch {epoch+1}/{NUM_EPOCHS} - Training'):
                images, labels = images.to(device), labels.to(device)
                
                # Apply mixup
                if random.random() < 0.3:  # Reduced mixup probability
                    images, labels = mixup((images, labels))
                
                # Zero the parameter gradients
                optimizer.zero_grad()
                
                # Mixed precision training
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                
                # Backward pass with gradient scaling
                scaler.scale(loss).backward()
                
                # Gradient clipping
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)  # Reduced gradient clipping
                
                # Update weights
                scaler.step(optimizer)
                scaler.update()
                
                # Statistics
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                if labels.dim() > 1:  # One-hot encoded
                    labels = torch.argmax(labels, dim=1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            # Calculate training metrics
            if len(train_loader) > 0:
                epoch_loss = running_loss / len(train_loader)
                epoch_acc = 100 * correct / total
                train_losses.append(epoch_loss)
                train_accuracies.append(epoch_acc)
            else:
                epoch_loss = float('inf')
                epoch_acc = 0.0
            
            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for images, labels in tqdm(val_loader, desc=f'Epoch {epoch+1}/{NUM_EPOCHS} - Validation'):
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    if labels.dim() > 1:  # One-hot encoded
                        labels = torch.argmax(labels, dim=1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
            
            # Calculate validation metrics
            if len(val_loader) > 0:
                val_loss = val_loss / len(val_loader)
                val_acc = 100 * val_correct / val_total
                val_losses.append(val_loss)
                val_accuracies.append(val_acc)
            else:
                val_loss = float('inf')
                val_acc = 0.0
            
            # Update learning rate
            scheduler.step()
            
            # Print statistics
            print(f'\nEpoch {epoch+1}/{NUM_EPOCHS}:')
            print(f'Training Loss: {epoch_loss:.4f}, Training Accuracy: {epoch_acc:.2f}%')
            print(f'Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_acc:.2f}%')
            
            # Early stopping check
            if val_loss < best_val_loss - MIN_DELTA:
                best_val_loss = val_loss
                patience_counter = 0
                # Save best model
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss,
                    'val_acc': val_acc,
                    'train_loss': epoch_loss,
                    'train_acc': epoch_acc,
                }, os.path.join(CHECKPOINT_DIR, f'best_model.pth'))
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    print(f'\nEarly stopping triggered after {epoch+1} epochs')
                    break
        
        # Plot training curves
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label='Training Loss')
        plt.plot(val_losses, label='Validation Loss')
        plt.title('Loss Curves')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(train_accuracies, label='Training Accuracy')
        plt.plot(val_accuracies, label='Validation Accuracy')
        plt.title('Accuracy Curves')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(CHECKPOINT_DIR, 'training_curves.png'))
        plt.close()
    
    except Exception as e:
        print(f"Error during training: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    train(use_balanced_dataset=True, use_one_hot=True) 