"""
Simple Data Download Script for Heart Disease Dataset
"""

import pandas as pd
import boto3
import urllib.request
from io import StringIO
from datetime import datetime
import argparse
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def download_dataset():
    """Download UCI Heart Disease dataset"""
    logger.info("Starting dataset download...")

    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

    column_names = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]

    # Download data
    logger.info(f"Downloading from {url}")
    data = urllib.request.urlopen(url).read().decode('utf-8')
    df = pd.read_csv(StringIO(data), names=column_names, na_values='?')

    logger.info(f"Dataset downloaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def upload_to_s3(df, bucket_name, project_name):
    """Upload dataset to S3"""
    logger.info(f"Uploading to S3 bucket: {bucket_name}")

    s3_client = boto3.client('s3')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Upload CSV
    s3_key = f"{project_name}/data/raw/heart_disease_{timestamp}.csv"
    csv_buffer = StringIO()
    df.to_csv(csv_buffer, index=False)

    s3_client.put_object(
        Bucket=bucket_name,
        Key=s3_key,
        Body=csv_buffer.getvalue().encode('utf-8'),
        ContentType='text/csv'
    )

    s3_uri = f"s3://{bucket_name}/{s3_key}"
    logger.info(f"Data uploaded to {s3_uri}")

    # Upload metadata
    import json
    metadata = {
        'timestamp': timestamp,
        'rows': len(df),
        'columns': len(df.columns),
        's3_uri': s3_uri
    }

    metadata_key = f"{project_name}/data/raw/metadata_{timestamp}.json"
    s3_client.put_object(
        Bucket=bucket_name,
        Key=metadata_key,
        Body=json.dumps(metadata, indent=2).encode('utf-8')
    )

    return s3_uri


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--bucket', required=True, help='S3 bucket name')
    parser.add_argument('--project', default='heart-disease', help='Project name')
    args = parser.parse_args()

    # Download and upload
    df = download_dataset()
    s3_uri = upload_to_s3(df, args.bucket, args.project)

    logger.info(f"SUCCESS - Data at {s3_uri}")
    return s3_uri


if __name__ == "__main__":
    main()