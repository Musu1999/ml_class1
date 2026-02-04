import argparse
import json
import boto3
import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def predict_single(endpoint_name, features, region):
    from botocore.config import Config
    # Set timeout to 2 minutes
    config = Config(read_timeout=120, connect_timeout=120, retries={'max_attempts': 0})
    runtime = boto3.client('sagemaker-runtime', region_name=region, config=config)

    payload = json.dumps({'features': features})
    
    response = runtime.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType='application/json',
        Body=payload
    )
    
    result = json.loads(response['Body'].read().decode())
    return result

def predict_batch(endpoint_name, features_list, region):
    results = []
    for features in features_list:
        result = predict_single(endpoint_name, features, region)
        results.append(result)
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--endpoint-name', required=True)
    parser.add_argument('--region', default='ap-south-1')
    parser.add_argument('--features', type=str, help='JSON string of features')
    parser.add_argument('--input-file', help='JSON file with features')
    args = parser.parse_args()
    
    if args.input_file:
        with open(args.input_file, 'r') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            results = predict_batch(args.endpoint_name, data, args.region)
        else:
            results = predict_single(args.endpoint_name, data['features'], args.region)
    
    elif args.features:
        features = json.loads(args.features)
        results = predict_single(args.endpoint_name, features, args.region)
    
    else:
        example_features = [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1, 9.085, 3.714, 2.381, 0, 0, 0]
        results = predict_single(args.endpoint_name, example_features, args.region)
    
    print(json.dumps(results, indent=2))
    
    prediction = results['predictions'][0]
    probability = results['probabilities'][0]
    
    logger.info(f"Prediction: {'Disease' if prediction == 1 else 'No Disease'}")
    logger.info(f"Confidence: {max(probability):.2%}")

if __name__ == '__main__':
    main()
