# ml_pipeline_with_sagemaker
"""
Data Preprocessing Script for Heart Disease Dataset
Runs on SageMaker Processing Job

This script:
1. Loads raw data from S3
2. Handles missing values
3. Engineers features
4. Splits and normalizes data
5. Saves processed data back to S3
"""

import os
import sys
import pandas as pd
import numpy as np
import boto3
import pickle
import argparse
import logging
from io import StringIO
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from datetime import datetime
import json

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_latest_data_from_s3(bucket_name, data_prefix):
    """Load the most recent raw data from S3"""
    logger.info(f"Loading data from s3://{bucket_name}/{data_prefix}/data/raw/")

    s3_client = boto3.client('s3')

    # List all CSV files in the raw data folder
    response = s3_client.list_objects_v2(
        Bucket=bucket_name,
        Prefix=f"{data_prefix}/data/raw/"
    )

    if 'Contents' not in response:
        raise FileNotFoundError(f"No files found in s3://{bucket_name}/{data_prefix}/data/raw/")

    # Find the most recent CSV file
    csv_files = [obj for obj in response['Contents'] if obj['Key'].endswith('.csv')]
    if not csv_files:
        raise FileNotFoundError("No CSV files found")

    latest_file = max(csv_files, key=lambda x: x['LastModified'])
    s3_key = latest_file['Key']

    logger.info(f"Loading file: {s3_key}")

    # Download and read CSV
    obj = s3_client.get_object(Bucket=bucket_name, Key=s3_key)
    df = pd.read_csv(StringIO(obj['Body'].read().decode('utf-8')))

    logger.info(f" Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    logger.info(f" Columns: {list(df.columns)}")

    return df, s3_key


def handle_missing_values(df):
    """Handle missing values in the dataset"""
    logger.info("Handling missing values...")

    missing_before = df.isnull().sum().sum()
    logger.info(f"  Missing values before: {missing_before}")

    if missing_before > 0:
        logger.info(f"  Missing by column:")
        for col in df.columns:
            missing = df[col].isnull().sum()
            if missing > 0:
                logger.info(f"    {col}: {missing}")

    # Numerical features: fill with median
    numerical_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
    for col in numerical_features:
        if col in df.columns and df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            logger.info(f"   Filled {col} with median: {median_val}")

    # Categorical features: fill with mode
    categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
    for col in categorical_features:
        if col in df.columns and df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            logger.info(f"   Filled {col} with mode: {mode_val}")

    missing_after = df.isnull().sum().sum()
    logger.info(f" Missing values after: {missing_after}")

    return df


def engineer_features(df):
    """Create new features from existing ones"""
    logger.info("Engineering features...")

    # Binary target (0 = no disease, 1+ = disease)
    if 'target' in df.columns:
        df['target_binary'] = (df['target'] > 0).astype(int)
        disease_count = (df['target_binary'] == 1).sum()
        no_disease_count = (df['target_binary'] == 0).sum()
        logger.info(f"  Created target_binary:")
        logger.info(f"    No disease (0): {no_disease_count}")
        logger.info(f"    Disease (1): {disease_count}")

    # Interaction features (clinically meaningful)
    df['age_bp_interaction'] = df['age'] * df['trestbps'] / 1000
    df['chol_age_ratio'] = df['chol'] / df['age']
    df['heart_rate_age_ratio'] = df['thalach'] / df['age']

    logger.info(f"  Created interaction features")

    # Risk flags (binary indicators)
    df['high_chol'] = (df['chol'] > 240).astype(int)
    df['high_bp'] = (df['trestbps'] > 140).astype(int)
    df['low_heart_rate'] = (df['thalach'] < 100).astype(int)

    high_chol_count = df['high_chol'].sum()
    high_bp_count = df['high_bp'].sum()
    low_hr_count = df['low_heart_rate'].sum()

    logger.info(f"   Created risk flags:")
    logger.info(f"    high_chol: {high_chol_count} patients")
    logger.info(f"    high_bp: {high_bp_count} patients")
    logger.info(f"    low_heart_rate: {low_hr_count} patients")

    logger.info(f" Feature engineering complete (Total features: {len(df.columns)})")

    return df


def split_and_normalize(df):
    """Split data into train/val/test and normalize"""
    logger.info("Splitting and normalizing data...")

    # Select features for modeling
    feature_cols = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal',
        'age_bp_interaction', 'chol_age_ratio', 'heart_rate_age_ratio',
        'high_chol', 'high_bp', 'low_heart_rate'
    ]

    X = df[feature_cols].values
    y = df['target_binary'].values

    logger.info(f"  Feature matrix: {X.shape}")
    logger.info(f"  Target vector: {y.shape}")

    # Split: 70% train, 15% validation, 15% test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp
    )

    logger.info(f"  Train set: {X_train.shape[0]} samples ({X_train.shape[0] / len(X) * 100:.1f}%)")
    logger.info(f"  Val set: {X_val.shape[0]} samples ({X_val.shape[0] / len(X) * 100:.1f}%)")
    logger.info(f"  Test set: {X_test.shape[0]} samples ({X_test.shape[0] / len(X) * 100:.1f}%)")

    # Class distribution
    logger.info(f"  Class distribution:")
    logger.info(f"    Train - Disease: {y_train.sum()}, No Disease: {len(y_train) - y_train.sum()}")
    logger.info(f"    Val - Disease: {y_val.sum()}, No Disease: {len(y_val) - y_val.sum()}")
    logger.info(f"    Test - Disease: {y_test.sum()}, No Disease: {len(y_test) - y_test.sum()}")

    # Normalize features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    logger.info(f" Normalization complete")
    logger.info(f"  Mean: {X_train_scaled.mean():.6f} (should be ~0)")
    logger.info(f"  Std: {X_train_scaled.std():.6f} (should be ~1)")

    return {
        'X_train': X_train_scaled,
        'X_val': X_val_scaled,
        'X_test': X_test_scaled,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'feature_names': feature_cols,
        'scaler': scaler
    }


def save_to_s3(data, bucket_name, data_prefix, output_path=None):
    """Save processed data to S3"""
    logger.info("Saving processed data to S3...")

    s3_client = boto3.client('s3')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Determine save path (SageMaker or direct)
    if output_path:
        # Running in SageMaker Processing - save to local output first
        base_path = output_path
        logger.info(f"  Using SageMaker output path: {base_path}")
    else:
        # Running standalone - save directly to S3
        base_path = '/tmp'
        logger.info(f"  Using temp path: {base_path}")

    # Save numpy arrays
    npz_filename = f'processed_data_{timestamp}.npz'
    npz_path = os.path.join(base_path, npz_filename)

    np.savez(
        npz_path,
        X_train=data['X_train'],
        X_val=data['X_val'],
        X_test=data['X_test'],
        y_train=data['y_train'],
        y_val=data['y_val'],
        y_test=data['y_test']
    )
    logger.info(f"   Saved NPZ to {npz_path}")

    # Save scaler
    scaler_filename = f'scaler_{timestamp}.pkl'
    scaler_path = os.path.join(base_path, scaler_filename)
    with open(scaler_path, 'wb') as f:
        pickle.dump(data['scaler'], f)
    logger.info(f"  Saved scaler to {scaler_path}")

    # Save metadata
    metadata = {
        'timestamp': timestamp,
        'train_samples': int(len(data['y_train'])),
        'val_samples': int(len(data['y_val'])),
        'test_samples': int(len(data['y_test'])),
        'num_features': int(data['X_train'].shape[1]),
        'feature_names': data['feature_names'],
        'train_disease_count': int(data['y_train'].sum()),
        'val_disease_count': int(data['y_val'].sum()),
        'test_disease_count': int(data['y_test'].sum())
    }

    metadata_filename = f'metadata_{timestamp}.json'
    metadata_path = os.path.join(base_path, metadata_filename)
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"   Saved metadata to {metadata_path}")

    # If not in SageMaker, upload to S3 manually
    if not output_path:
        # Upload NPZ
        npz_key = f"{data_prefix}/data/processed/{npz_filename}"
        s3_client.upload_file(npz_path, bucket_name, npz_key)
        logger.info(f"   Uploaded to s3://{bucket_name}/{npz_key}")

        # Upload scaler
        scaler_key = f"{data_prefix}/models/scalers/{scaler_filename}"
        s3_client.upload_file(scaler_path, bucket_name, scaler_key)
        logger.info(f"   Uploaded to s3://{bucket_name}/{scaler_key}")

        # Upload metadata
        metadata_key = f"{data_prefix}/data/processed/{metadata_filename}"
        s3_client.upload_file(metadata_path, bucket_name, metadata_key)
        logger.info(f"   Uploaded to s3://{bucket_name}/{metadata_key}")

        metadata['npz_s3_uri'] = f"s3://{bucket_name}/{npz_key}"
        metadata['scaler_s3_uri'] = f"s3://{bucket_name}/{scaler_key}"

    logger.info(" All files saved successfully")

    return timestamp, metadata


def main():
    parser = argparse.ArgumentParser(description='Preprocess heart disease data')
    parser.add_argument('--bucket', required=True, help='S3 bucket name')
    parser.add_argument('--prefix', default='heart-disease', help='Data prefix in S3')
    parser.add_argument('--output-path', default=None, help='Output path (for SageMaker)')

    args = parser.parse_args()

    logger.info("=" * 70)
    logger.info("HEART DISEASE DATA PREPROCESSING")
    logger.info("=" * 70)
    logger.info(f"  Bucket: {args.bucket}")
    logger.info(f"  Prefix: {args.prefix}")
    logger.info(f"  Output: {args.output_path or 'Direct to S3'}")
    logger.info("=" * 70)

    try:
        # Step 1: Load data
        df, source_file = load_latest_data_from_s3(args.bucket, args.prefix)

        # Step 2: Handle missing values
        df = handle_missing_values(df)

        # Step 3: Engineer features
        df = engineer_features(df)

        # Step 4: Split and normalize
        processed_data = split_and_normalize(df)

        # Step 5: Save to S3
        timestamp, metadata = save_to_s3(
            processed_data,
            args.bucket,
            args.prefix,
            args.output_path
        )

        logger.info("\n" + "=" * 70)
        logger.info(" PREPROCESSING COMPLETE")
        logger.info("=" * 70)
        logger.info(f"  Source: {source_file}")
        logger.info(f"  Timestamp: {timestamp}")
        logger.info(f"  Train: {metadata['train_samples']} samples")
        logger.info(f"  Val: {metadata['val_samples']} samples")
        logger.info(f"  Test: {metadata['test_samples']} samples")
        logger.info(f"  Features: {metadata['num_features']}")
        logger.info("=" * 70)

        # Write success marker for SageMaker
        if args.output_path:
            with open(os.path.join(args.output_path, 'SUCCESS'), 'w') as f:
                f.write('Preprocessing completed successfully\n')

        return 0

    except Exception as e:
        logger.error(f" PREPROCESSING FAILED: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
