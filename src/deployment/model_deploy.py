import os
import sys
import argparse
import json
import logging
import boto3
import tarfile
import shutil
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_sagemaker_model(bucket, prefix, role_arn, region):
    logger.info("="*70)
    logger.info("PREPARING SAGEMAKER MODEL ARTIFACT")
    logger.info("="*70)

    sagemaker = boto3.client('sagemaker', region_name=region)
    s3 = boto3.client('s3')

    # 1. Find the latest training artifact
    response = s3.list_objects_v2(Bucket=bucket, Prefix=f"{prefix}/models/output/")
    model_files = [obj for obj in response.get('Contents', []) if 'model.tar.gz' in obj['Key']]

    if not model_files:
        raise FileNotFoundError(f"No model found in s3://{bucket}/{prefix}/models/output/")

    latest_model = max(model_files, key=lambda x: x['LastModified'])
    training_model_uri = f"s3://{bucket}/{latest_model['Key']}"
    logger.info(f"Found training artifact: {training_model_uri}")

    # 2. Download, Extract, and Repackage
    local_tar = "model.tar.gz"
    s3.download_file(bucket, latest_model['Key'], local_tar)

    # Create a temp directory to rebuild the tarball
    tmp_dir = "model_tmp"
    if os.path.exists(tmp_dir): shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir)
    os.makedirs(os.path.join(tmp_dir, "code"))

    # Extract existing model (model.pth)
    with tarfile.open(local_tar, 'r:gz') as tar:
        tar.extractall(path=tmp_dir)

    # Copy inference script into /code/ folder
    inference_script = "src/inference/inference.py"
    shutil.copy(inference_script, os.path.join(tmp_dir, "code", "inference.py"))

    # Create NEW tarball from the temp directory contents
    new_tar = "deploy_model.tar.gz"
    with tarfile.open(new_tar, 'w:gz') as tar:
        # Change directory to tmp_dir to keep tarball root clean
        for item in os.listdir(tmp_dir):
            tar.add(os.path.join(tmp_dir, item), arcname=item)

    # 3. Upload the new deployment-ready artifact
    deploy_key = f"{prefix}/models/deploy/model.tar.gz"
    s3.upload_file(new_tar, bucket, deploy_key)
    deploy_model_uri = f"s3://{bucket}/{deploy_key}"
    logger.info(f"Uploaded inference-ready model to: {deploy_model_uri}")

    # 4. Create the SageMaker Model Object
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    model_name = f"heart-disease-model-{timestamp}"
    image_uri = f"763104351884.dkr.ecr.{region}.amazonaws.com/pytorch-inference:2.0.0-cpu-py310"

    response = sagemaker.create_model(
        ModelName=model_name,
        PrimaryContainer={
            'Image': image_uri,
            'ModelDataUrl': deploy_model_uri
        },
        ExecutionRoleArn=role_arn
    )

    logger.info(f"SageMaker Model created: {model_name}")

    # Cleanup temp files
    shutil.rmtree(tmp_dir)
    os.remove(local_tar)
    os.remove(new_tar)

    return model_name, deploy_model_uri


def create_endpoint_config(model_name, region):
    logger.info("Creating endpoint configuration...")
    
    sagemaker = boto3.client('sagemaker', region_name=region)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    config_name = f"heart-disease-config-{timestamp}"
    
    response = sagemaker.create_endpoint_config(
        EndpointConfigName=config_name,
        ProductionVariants=[{
            'VariantName': 'AllTraffic',
            'ModelName': model_name,
            'InstanceType': 'ml.t2.medium',
            'InitialInstanceCount': 1,
            'InitialVariantWeight': 1.0
        }]
    )
    
    logger.info(f"Endpoint config created: {config_name}")
    return config_name

def create_or_update_endpoint(config_name, region, endpoint_name=None):
    logger.info("Creating/updating endpoint...")
    
    sagemaker = boto3.client('sagemaker', region_name=region)
    
    try:
        # Check if endpoint exists
        sagemaker.describe_endpoint(EndpointName=endpoint_name)
        logger.info(f"Updating existing endpoint: {endpoint_name}")
        sagemaker.update_endpoint(EndpointName=endpoint_name, EndpointConfigName=config_name)
    except sagemaker.exceptions.ClientError:
        logger.info(f"Creating new endpoint: {endpoint_name}")
        sagemaker.create_endpoint(EndpointName=endpoint_name, EndpointConfigName=config_name)
    
    logger.info(f"Endpoint: {endpoint_name}")
    return endpoint_name

def wait_for_endpoint(endpoint_name, region):
    logger.info(f"Waiting for endpoint {endpoint_name} to be InService...")
    
    sagemaker = boto3.client('sagemaker', region_name=region)
    
    import time
    while True:
        response = sagemaker.describe_endpoint(EndpointName=endpoint_name)
        status = response['EndpointStatus']
        
        logger.info(f"Status: {status}")
        
        if status == 'InService':
            logger.info("Endpoint is ready!")
            break
        elif status in ['Failed', 'RollingBack']:
            failure_reason = response.get('FailureReason', 'Unknown')
            raise Exception(f"Endpoint creation failed: {failure_reason}")
        
        time.sleep(30)

def deploy(bucket, prefix, role_arn, region, output_file, endpoint_name=None):
    logger.info("="*70)
    logger.info("MODEL DEPLOYMENT")
    logger.info("="*70)
    
    model_name, model_uri = create_sagemaker_model(bucket, prefix, role_arn, region)
    config_name = create_endpoint_config(model_name, region)
    endpoint_name = create_or_update_endpoint(config_name, region, endpoint_name)
    
    wait_for_endpoint(endpoint_name, region)
    
    deployment_info = {
        'model_name': model_name,
        'config_name': config_name,
        'endpoint_name': endpoint_name,
        'model_uri': model_uri,
        'timestamp': datetime.now().isoformat()
    }
    
    with open(output_file, 'w') as f:
        json.dump(deployment_info, f, indent=2)
    
    logger.info("="*70)
    logger.info("DEPLOYMENT COMPLETE")
    logger.info(f"Endpoint: {endpoint_name}")
    logger.info("="*70)
    
    return deployment_info

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--bucket', required=True)
    parser.add_argument('--prefix', default='heart-disease')
    parser.add_argument('--role-arn', required=True)
    parser.add_argument('--region', default='ap-south-1')
    parser.add_argument('--output-file', default='deployment_info.json')
    # Added argument to handle GitHub env variable
    parser.add_argument('--endpoint-name', required=True)
    args = parser.parse_args()
    
    try:
        deploy(
            args.bucket, 
            args.prefix, 
            args.role_arn, 
            args.region, 
            args.output_file,
            args.endpoint_name # Passed to the deploy function
        )
        sys.exit(0)
    except Exception as e:
        logger.error(f"Deployment failed: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
