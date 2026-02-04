import os
import json
import torch
import torch.nn as nn
import numpy as np
import pickle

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

def model_fn(model_dir):
    device = torch.device('cpu')
    model = HeartDiseaseNN(input_size=19).to(device)
    
    model_path = os.path.join(model_dir, 'model.pth')
    # ADD weights_only=False to fix the PyTorch 2.6 + NumPy conflict
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    return model

def input_fn(request_body, request_content_type):
    if request_content_type == 'application/json':
        data = json.loads(request_body)
        return np.array(data['features'], dtype=np.float32)
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_data, model):
    device = torch.device('cpu')
    
    if len(input_data.shape) == 1:
        input_data = input_data.reshape(1, -1)
    
    input_tensor = torch.FloatTensor(input_data).to(device)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        _, predictions = torch.max(outputs, 1)
    
    return {
        'predictions': predictions.cpu().numpy().tolist(),
        'probabilities': probabilities.cpu().numpy().tolist()
    }

def output_fn(prediction, response_content_type):
    if response_content_type == 'application/json':
        return json.dumps(prediction)
    else:
        raise ValueError(f"Unsupported content type: {response_content_type}")
