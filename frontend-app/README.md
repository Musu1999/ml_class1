# Heart Disease Prediction Web Application

Modern web interface for heart disease prediction using the SageMaker endpoint.

## Features

 **Single Patient Prediction**
- Interactive form with all 13 clinical features
- Real-time prediction results
- Risk level assessment
- Visual feedback with color-coded results

 **Batch/CSV Prediction**
- Upload CSV files with multiple patients
- Bulk prediction processing
- Summary statistics
- Downloadable results
- Sample CSV template

 **RESTful API**
- `/predict` - Single prediction
- `/predict/batch` - Multiple predictions
- `/predict/csv` - CSV file upload
- Full API documentation

## Quick Start

### Option 1: Docker (Recommended)

```bash
# Set AWS credentials
export AWS_ACCESS_KEY_ID=your-key
export AWS_SECRET_ACCESS_KEY=your-secret

# Start services
docker-compose up -d

# Access the app
# Web UI: http://localhost:5000
# API: http://localhost:8000
# API Docs: http://localhost:8000/docs

```

### Option 2: Local Development

**1. Install dependencies:**
```bash
pip install -r requirements.txt
```

**2. Start API server:**
```bash
cd backend
export SAGEMAKER_ENDPOINT=heart-disease-endpoint
export AWS_REGION=ap-south-1
python api.py
```

**3. Start web server (new terminal):**
```bash
cd backend
export API_URL=http://localhost:8000
python app.py
```

**4. Access:**
- Web UI: http://localhost:5000
- API: http://localhost:8000
- API Docs: http://localhost:8000/docs
- Docker install docs: https://docs.docker.com/engine/install/ubuntu/

## API Usage

### Single Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 63,
    "sex": 1,
    "cp": 3,
    "trestbps": 145,
    "chol": 233,
    "fbs": 1,
    "restecg": 0,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 2.3,
    "slope": 0,
    "ca": 0,
    "thal": 1
  }'
```

### CSV Upload

```bash
curl -X POST http://localhost:8000/predict/csv \
  -F "file=@patients.csv"
```

## CSV Format

Required columns:
```
age,sex,cp,trestbps,chol,fbs,restecg,thalach,exang,oldpeak,slope,ca,thal
63,1,3,145,233,1,0,150,0,2.3,0,0,1
37,1,2,130,250,0,1,187,0,3.5,0,0,2
```

## Feature Descriptions

| Feature | Description | Values |
|---------|-------------|--------|
| age | Age in years | 1-120 |
| sex | Sex | 0=Female, 1=Male |
| cp | Chest pain type | 0-3 |
| trestbps | Resting blood pressure (mm Hg) | 50-250 |
| chol | Serum cholesterol (mg/dl) | 100-600 |
| fbs | Fasting blood sugar > 120 mg/dl | 0=No, 1=Yes |
| restecg | Resting ECG results | 0-2 |
| thalach | Maximum heart rate | 50-250 |
| exang | Exercise induced angina | 0=No, 1=Yes |
| oldpeak | ST depression | 0-10 |
| slope | Slope of peak exercise ST | 0-2 |
| ca | Major vessels (0-3) | 0-3 |
| thal | Thalassemia | 1-3 |

## Project Structure

```
frontend-app/
├── backend/
│   ├── api.py              # FastAPI backend
│   └── app.py              # Flask web server
├── frontend/
│   ├── templates/
│   │   ├── index.html      # Single prediction UI
│   │   └── batch.html      # Batch prediction UI
│   └── static/
│       ├── css/
│       │   └── style.css   # Styles
│       └── js/
│           ├── app.js      # Single prediction JS
│           └── batch.js    # Batch prediction JS
├── docker-compose.yml
├── Dockerfile.api
├── Dockerfile.web
├── requirements.txt
└── README.md
```

## Configuration

### Environment Variables

**API (backend/api.py):**
- `SAGEMAKER_ENDPOINT` - SageMaker endpoint name (default: `heart-disease-endpoint`)
- `AWS_REGION` - AWS region (default: `ap-south-1`)

**Web (backend/app.py):**
- `API_URL` - API server URL (default: `http://localhost:8000`)

## Screenshots



## Security Notes

 **For Production:**
1. Add authentication/authorization
2. Enable HTTPS/SSL
3. Implement rate limiting
4. Add input validation
5. Use environment variables for secrets
6. Enable CORS properly
7. Add logging and monitoring

## Troubleshooting

### Endpoint not found
```bash
# Check endpoint exists
aws sagemaker describe-endpoint --endpoint-name heart-disease-endpoint

# Update endpoint name in environment
export SAGEMAKER_ENDPOINT=your-endpoint-name
```

### AWS credentials error
```bash
# Configure AWS CLI
aws configure

# Or set environment variables
export AWS_ACCESS_KEY_ID=your-key
export AWS_SECRET_ACCESS_KEY=your-secret
export AWS_REGION=ap-south-1
```

### Port already in use
```bash
# Change ports in docker-compose.yml or when running locally
python app.py --port 5001
```

## License

MIT License

## Support

For issues or questions, please open a GitHub issue.
