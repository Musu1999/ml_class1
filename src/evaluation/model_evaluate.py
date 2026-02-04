import os
import sys
import argparse
import json
import logging
import numpy as np
import boto3
import tarfile
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix, 
                            classification_report, roc_curve)
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class HeartDiseaseNN(nn.Module):
    def __init__(self, input_size=19, dropout_rate=0.3):
        super(HeartDiseaseNN, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.fc3 = nn.Linear(64, 32)
        self.bn3 = nn.BatchNorm1d(32)
        self.dropout3 = nn.Dropout(0.2)
        self.fc4 = nn.Linear(32, 2)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout2(x)
        x = self.fc3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.dropout3(x)
        x = self.fc4(x)
        return x

def download_from_s3(bucket, prefix):
    s3 = boto3.client('s3')
    
    response = s3.list_objects_v2(Bucket=bucket, Prefix=f"{prefix}/models/output/")
    model_files = [obj for obj in response.get('Contents', []) if 'model.tar.gz' in obj['Key']]
    if model_files:
        latest_model = max(model_files, key=lambda x: x['LastModified'])
        s3.download_file(bucket, latest_model['Key'], 'model.tar.gz')
        logger.info(f"Downloaded model: {latest_model['Key']}")
    
    response = s3.list_objects_v2(Bucket=bucket, Prefix=f"{prefix}/data/processed/")
    npz_files = [obj for obj in response.get('Contents', []) if obj['Key'].endswith('.npz')]
    if npz_files:
        latest_data = max(npz_files, key=lambda x: x['LastModified'])
        s3.download_file(bucket, latest_data['Key'], 'processed_data.npz')
        logger.info(f"Downloaded data: {latest_data['Key']}")

def evaluate_model(bucket, prefix, output_path):
    logger.info("="*70)
    logger.info("MODEL EVALUATION")
    logger.info("="*70)
    
    download_from_s3(bucket, prefix)
    
    with tarfile.open('model.tar.gz', 'r:gz') as tar:
        tar.extractall()
    
    data = np.load('processed_data.npz')
    X_test = data['X_test']
    y_test = data['y_test']
    
    logger.info(f"Test set: {X_test.shape}")
    
    device = torch.device('cpu')
    model = HeartDiseaseNN(input_size=X_test.shape[1]).to(device)
    # weights_only=False is required to load checkpoints containing numpy types
    checkpoint = torch.load('model.pth', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    with torch.no_grad():
        X_test_tensor = torch.FloatTensor(X_test).to(device)
        outputs = model(X_test_tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        _, predicted = torch.max(outputs, 1)
        y_pred = predicted.cpu().numpy()
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    auc = roc_auc_score(y_test, probs[:, 1])
    
    cm = confusion_matrix(y_test, y_pred)
    
    results = {
        'test_accuracy': float(accuracy),
        'test_precision': float(precision),
        'test_recall': float(recall),
        'test_f1': float(f1),
        'test_auc': float(auc),
        'confusion_matrix': cm.tolist(),
        'classification_report': classification_report(y_test, y_pred, target_names=['No Disease', 'Disease'], output_dict=True)
    }
    
    logger.info(f"Test Accuracy: {accuracy:.4f}")
    logger.info(f"Test AUC: {auc:.4f}")
    logger.info(f"Test F1: {f1:.4f}")
    
    os.makedirs(output_path, exist_ok=True)
    
    with open(f'{output_path}/evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Disease', 'Disease'], yticklabels=['No Disease', 'Disease'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(f'{output_path}/confusion_matrix.png', dpi=300, bbox_inches='tight')
    
    fpr, tpr, _ = roc_curve(y_test, probs[:, 1])
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'AUC = {auc:.3f}')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(f'{output_path}/roc_curve.png', dpi=300, bbox_inches='tight')
    
    s3 = boto3.client('s3')
    for file in ['evaluation_results.json', 'confusion_matrix.png', 'roc_curve.png']:
        s3.upload_file(f'{output_path}/{file}', bucket, f'{prefix}/evaluation/{file}')
    
    logger.info("="*70)
    logger.info("EVALUATION COMPLETE")
    logger.info("="*70)
    
    return results

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bucket', required=True)
    parser.add_argument('--prefix', default='heart-disease')
    parser.add_argument('--output-path', default='/tmp/evaluation')
    args = parser.parse_args()
    
    try:
        evaluate_model(args.bucket, args.prefix, args.output_path)
        sys.exit(0)
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
