"""
PyTorch Model Training Script for Heart Disease Prediction
Runs on SageMaker Training Job

This script:
1. Loads processed data from S3
2. Trains PyTorch deep learning model
3. Validates on validation set
4. Saves best model to S3
"""

import os
import sys
import argparse
import json
import logging
import numpy as np
import boto3

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from datetime import datetime

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ============================================================================
# Model Architecture
# ============================================================================
class HeartDiseaseNN(nn.Module):
    """
    Deep Neural Network for Heart Disease Prediction

    Architecture:
    - Input: 19 features
    - Hidden 1: 128 neurons + BatchNorm + Dropout
    - Hidden 2: 64 neurons + BatchNorm + Dropout
    - Hidden 3: 32 neurons + BatchNorm + Dropout
    - Output: 2 classes (binary classification)
    """

    def __init__(self, input_size=19, dropout_rate=0.3):
        super(HeartDiseaseNN, self).__init__()

        # Layer 1
        self.fc1 = nn.Linear(input_size, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.dropout1 = nn.Dropout(dropout_rate)

        # Layer 2
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.dropout2 = nn.Dropout(dropout_rate)

        # Layer 3
        self.fc3 = nn.Linear(64, 32)
        self.bn3 = nn.BatchNorm1d(32)
        self.dropout3 = nn.Dropout(0.2)

        # Output layer
        self.fc4 = nn.Linear(32, 2)

        self.relu = nn.ReLU()

    def forward(self, x):
        # Layer 1
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout1(x)

        # Layer 2
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout2(x)

        # Layer 3
        x = self.fc3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.dropout3(x)

        # Output
        x = self.fc4(x)

        return x


# ============================================================================
# Training Functions
# ============================================================================
def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = accuracy_score(all_labels, all_preds)

    return epoch_loss, epoch_acc


def validate_epoch(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs.data, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    epoch_loss = running_loss / len(val_loader)
    epoch_acc = accuracy_score(all_labels, all_preds)

    # Calculate additional metrics
    all_probs = np.array(all_probs)
    try:
        epoch_auc = roc_auc_score(all_labels, all_probs[:, 1]) if len(np.unique(all_labels)) > 1 else 0.0
        epoch_f1 = f1_score(all_labels, all_preds, average='weighted')
    except:
        epoch_auc = 0.0
        epoch_f1 = 0.0

    return epoch_loss, epoch_acc, epoch_auc, epoch_f1


def load_data_from_s3_or_local(data_path, bucket, prefix):
    """Load processed data from S3 or local path"""
    logger.info(f"Loading data from {data_path}")

    # Check if data_path is local or S3
    if os.path.exists(data_path):
        # Local file
        logger.info("  Loading from local file")
        data = np.load(data_path)
    else:
        # Try to find in S3
        logger.info("  File not found locally, searching S3...")
        s3_client = boto3.client('s3')

        # List processed data files
        response = s3_client.list_objects_v2(
            Bucket=bucket,
            Prefix=f"{prefix}/data/processed/"
        )

        if 'Contents' not in response:
            raise FileNotFoundError(f"No processed data found in S3")

        # Find the most recent .npz file
        npz_files = [obj for obj in response['Contents'] if obj['Key'].endswith('.npz')]
        if not npz_files:
            raise FileNotFoundError("No .npz files found")

        latest_file = max(npz_files, key=lambda x: x['LastModified'])
        s3_key = latest_file['Key']

        logger.info(f"  Found: s3://{bucket}/{s3_key}")

        # Download to local
        local_path = '/tmp/processed_data.npz'
        s3_client.download_file(bucket, s3_key, local_path)
        data = np.load(local_path)

    X_train = data['X_train']
    X_val = data['X_val']
    y_train = data['y_train']
    y_val = data['y_val']

    logger.info(f" Data loaded:")
    logger.info(f"  Train: {X_train.shape}")
    logger.info(f"  Val: {X_val.shape}")

    return X_train, X_val, y_train, y_val


def train(args):
    """Main training function"""

    logger.info("="*70)
    logger.info("HEART DISEASE MODEL TRAINING")
    logger.info("="*70)

    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"  Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"  GPU: {torch.cuda.get_device_name(0)}")

    # Load data
    X_train, X_val, y_train, y_val = load_data_from_s3_or_local(
        args.data_path,
        args.bucket,
        args.prefix
    )

    # Create datasets
    train_dataset = TensorDataset(
        torch.FloatTensor(X_train),
        torch.LongTensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.FloatTensor(X_val),
        torch.LongTensor(y_val)
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0  # SageMaker compatibility
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0
    )

    logger.info(f"  Batch size: {args.batch_size}")
    logger.info(f"  Train batches: {len(train_loader)}")
    logger.info(f"  Val batches: {len(val_loader)}")
    logger.info("="*70)

    # Initialize model
    model = HeartDiseaseNN(
        input_size=X_train.shape[1],
        dropout_rate=args.dropout_rate
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"  Model parameters: {total_params:,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=10,
        verbose=True
    )

    # Training loop
    logger.info("\nStarting training...")
    logger.info("-"*70)

    best_val_loss = float('inf')
    best_val_acc = 0.0
    patience_counter = 0
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_auc': [],
        'val_f1': []
    }

    import time
    start_time = time.time()

    for epoch in range(args.epochs):
        epoch_start = time.time()

        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )

        # Validate
        val_loss, val_acc, val_auc, val_f1 = validate_epoch(
            model, val_loader, criterion, device
        )

        # Update scheduler
        scheduler.step(val_loss)

        # Save history
        history['train_loss'].append(float(train_loss))
        history['train_acc'].append(float(train_acc))
        history['val_loss'].append(float(val_loss))
        history['val_acc'].append(float(val_acc))
        history['val_auc'].append(float(val_auc))
        history['val_f1'].append(float(val_f1))

        epoch_time = time.time() - epoch_start

        # Log progress
        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(
                f"Epoch [{epoch+1:3d}/{args.epochs}] ({epoch_time:.1f}s) | "
                f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, AUC: {val_auc:.4f}"
            )

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0

            # Save model checkpoint
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_acc': val_acc,
                'val_auc': val_auc,
                'val_f1': val_f1,
                'hyperparameters': vars(args)
            }

            model_path = os.path.join(args.model_dir, 'model.pth')
            torch.save(checkpoint, model_path)
            logger.info(f"  ✓ Best model saved (val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f})")
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= args.early_stopping_patience:
            logger.info(f"\n⚠ Early stopping triggered at epoch {epoch+1}")
            break

    total_time = time.time() - start_time

    # Save training history
    history_path = os.path.join(args.model_dir, 'training_history.json')
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)

    # Save final metrics
    final_metrics = {
        'best_val_loss': float(best_val_loss),
        'best_val_acc': float(best_val_acc),
        'final_val_loss': float(history['val_loss'][-1]),
        'final_val_acc': float(history['val_acc'][-1]),
        'final_val_auc': float(history['val_auc'][-1]),
        'total_epochs': len(history['train_loss']),
        'training_time_seconds': float(total_time),
        'training_time_minutes': float(total_time / 60)
    }

    metrics_path = os.path.join(args.model_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(final_metrics, f, indent=2)

    logger.info("-"*70)
    logger.info("✓ TRAINING COMPLETE")
    logger.info("="*70)
    logger.info(f"  Total time: {total_time/60:.2f} minutes")
    logger.info(f"  Total epochs: {len(history['train_loss'])}")
    logger.info(f"  Best val loss: {best_val_loss:.4f}")
    logger.info(f"  Best val acc: {best_val_acc:.4f}")
    logger.info(f"  Final val AUC: {history['val_auc'][-1]:.4f}")
    logger.info(f"  Model saved to: {args.model_dir}")
    logger.info("="*70)

    return model, history, final_metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # Data paths
    parser.add_argument('--bucket', type=str, required=True, help='S3 bucket name')
    parser.add_argument('--prefix', type=str, default='heart-disease', help='S3 prefix')
    parser.add_argument('--data-path', type=str, default='/opt/ml/input/data/training/processed_data.npz')
    parser.add_argument('--model-dir', type=str, default=os.environ.get('SM_MODEL_DIR', '/opt/ml/model'))

    # Hyperparameters
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--weight-decay', type=float, default=1e-5)
    parser.add_argument('--dropout-rate', type=float, default=0.3)
    parser.add_argument('--early-stopping-patience', type=int, default=15)

    args = parser.parse_args()

    try:
        # Train model
        model, history, metrics = train(args)

        logger.info("\n Training job completed successfully!")
        sys.exit(0)

    except Exception as e:
        logger.error(f"\n Training failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
