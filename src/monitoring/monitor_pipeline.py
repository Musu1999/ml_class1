import argparse
import json
import boto3
import logging
from datetime import datetime, timedelta

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def check_endpoint_metrics(endpoint_name, region, hours=24):
    cloudwatch = boto3.client('cloudwatch', region_name=region)
    
    end_time = datetime.utcnow()
    start_time = end_time - timedelta(hours=hours)
    
    metrics = {
        'ModelLatency': [],
        'Invocations': [],
        'ModelInvocations': []
    }
    
    for metric_name in metrics.keys():
        response = cloudwatch.get_metric_statistics(
            Namespace='AWS/SageMaker',
            MetricName=metric_name,
            Dimensions=[
                {'Name': 'EndpointName', 'Value': endpoint_name},
                {'Name': 'VariantName', 'Value': 'AllTraffic'}
            ],
            StartTime=start_time,
            EndTime=end_time,
            Period=3600,
            Statistics=['Average', 'Sum']
        )
        
        metrics[metric_name] = response['Datapoints']
    
    return metrics

def check_model_drift(bucket, prefix, threshold=0.1):
    s3 = boto3.client('s3')
    
    try:
        response = s3.list_objects_v2(
            Bucket=bucket,
            Prefix=f"{prefix}/monitoring/"
        )
        
        if 'Contents' in response:
            drift_files = [obj for obj in response['Contents'] if 'drift_report' in obj['Key']]
            
            if drift_files:
                latest_drift = max(drift_files, key=lambda x: x['LastModified'])
                obj = s3.get_object(Bucket=bucket, Key=latest_drift['Key'])
                drift_report = json.loads(obj['Body'].read().decode())
                
                drift_score = drift_report.get('drift_score', 0)
                
                if drift_score > threshold:
                    logger.warning(f"Model drift detected: {drift_score:.2%}")
                    return True, drift_score
                else:
                    logger.info(f"No significant drift: {drift_score:.2%}")
                    return False, drift_score
        
        return False, 0.0
    
    except Exception as e:
        logger.error(f"Error checking drift: {e}")
        return False, 0.0

def trigger_retraining(bucket, prefix, region):
    logger.info("Triggering model retraining...")
    
    # Option 1: Trigger via GitHub Actions webhook
    # Option 2: Trigger via EventBridge/Step Functions
    # Option 3: Create a new training job directly
    
    # Example: Create metadata for retraining
    s3 = boto3.client('s3')
    
    retrain_metadata = {
        'trigger_time': datetime.utcnow().isoformat(),
        'trigger_reason': 'model_drift_detected',
        'status': 'pending'
    }
    
    s3.put_object(
        Bucket=bucket,
        Key=f"{prefix}/retraining/trigger_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json",
        Body=json.dumps(retrain_metadata, indent=2)
    )
    
    logger.info("Retraining trigger created")
    return retrain_metadata

def monitor_pipeline(endpoint_name, bucket, prefix, region, drift_threshold):
    logger.info("="*70)
    logger.info("PIPELINE MONITORING")
    logger.info("="*70)
    
    metrics = check_endpoint_metrics(endpoint_name, region)
    
    logger.info("\nEndpoint Metrics (last 24h):")
    for metric_name, datapoints in metrics.items():
        if datapoints:
            avg_value = sum(d['Average'] for d in datapoints) / len(datapoints)
            logger.info(f"  {metric_name}: {avg_value:.2f}")
        else:
            logger.info(f"  {metric_name}: No data")
    
    drift_detected, drift_score = check_model_drift(bucket, prefix, drift_threshold)
    
    monitoring_report = {
        'timestamp': datetime.utcnow().isoformat(),
        'endpoint_name': endpoint_name,
        'metrics': {k: len(v) for k, v in metrics.items()},
        'drift_detected': drift_detected,
        'drift_score': float(drift_score),
        'retraining_triggered': False
    }
    
    if drift_detected:
        retrain_info = trigger_retraining(bucket, prefix, region)
        monitoring_report['retraining_triggered'] = True
        monitoring_report['retrain_info'] = retrain_info
    
    s3 = boto3.client('s3')
    s3.put_object(
        Bucket=bucket,
        Key=f"{prefix}/monitoring/report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json",
        Body=json.dumps(monitoring_report, indent=2)
    )
    
    logger.info("="*70)
    logger.info("MONITORING COMPLETE")
    logger.info("="*70)
    
    return monitoring_report

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--endpoint-name', required=True)
    parser.add_argument('--bucket', required=True)
    parser.add_argument('--prefix', default='heart-disease')
    parser.add_argument('--region', default='ap-south-1')
    parser.add_argument('--drift-threshold', type=float, default=0.1)
    args = parser.parse_args()
    
    try:
        monitor_pipeline(args.endpoint_name, args.bucket, args.prefix, args.region, args.drift_threshold)
    except Exception as e:
        logger.error(f"Monitoring failed: {str(e)}")
        import traceback
        traceback.print_exc()
