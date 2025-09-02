# 🚀 ETD Prediction Service

A sophisticated AI-powered Estimated Time of Departure (ETD) prediction service for transportation systems, built with FastAPI, Facebook Prophet, and scikit-learn.

## 🌟 Features

- **🤖 AI-Powered Predictions**: Uses Facebook Prophet + scikit-learn ensemble for accurate ETD predictions
- **🌞 Regular Queue Support**: Real-time ETD for immediate departure scenarios (6-10 minutes)
- **🌙 Overnight Queue Support**: Specialized ETD for early morning departures (3.5 hours)
- **🎯 Universal Model**: Single AI model handles all destinations efficiently
- **⚡ Fast Performance**: Sub-100ms response times
- **📊 Real-time Queue Integration**: Considers current queue data and vehicle availability
- **🔧 Separate Endpoints**: Dedicated APIs for regular and overnight queues

## 🏗️ Architecture

### **Regular Queue System**
- **Endpoint**: `/api/v1/etd/predict`
- **Use Case**: Immediate departure scenarios
- **ETD Range**: 6-10 minutes
- **Model**: Universal AI model (Prophet + scikit-learn)

### **Overnight Queue System**
- **Endpoint**: `/api/v1/etd/predict-overnight`
- **Use Case**: Early morning departure scenarios
- **ETD Range**: 3.5 hours
- **Model**: Mixed strategy (opening time + AI models)

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- PostgreSQL database
- Required Python packages (see `requirements.txt`)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd eta_prediction_service
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up database**
   ```bash
   # Configure your database connection in config/database.py
   # Create necessary tables (see database schema)
   ```

4. **Train the universal model**
   ```bash
   python train_universal_model.py
   ```

5. **Start the service**
   ```bash
   python src/main.py --mode api --host 0.0.0.0 --port 8000
   ```

## 📡 API Endpoints

### Regular Queue ETD
```http
POST /api/v1/etd/predict
Content-Type: application/json

{
  "destination_id": "tunis-main-station",
  "seats_needed": 2
}
```

**Response:**
```json
{
  "etd_hours": 0.15,
  "estimated_etd": 0.15,
  "predicted_time": "2025-09-01T08:30:00Z",
  "confidence": 0.95,
  "model_used": "universal_ai_prophet_sklearn",
  "queue_status": "vehicle_available"
}
```

### Overnight Queue ETD
```http
POST /api/v1/etd/predict-overnight
Content-Type: application/json

{
  "destination_id": "gafsa-main-station",
  "seats_needed": 2
}
```

**Response:**
```json
{
  "etd_hours": 3.5,
  "estimated_etd": 3.5,
  "predicted_time": "2025-09-01T06:00:00Z",
  "confidence": 0.95,
  "model_used": "overnight_enhanced_ai_prophet_sklearn",
  "queue_status": "waiting_for_vehicles"
}
```

## 🤖 AI Model Architecture

### **Universal Model Components**
- **Facebook Prophet**: Time series forecasting
- **Scikit-learn Ensemble**: Ridge, Lasso, Random Forest, Gradient Boosting
- **Feature Engineering**: 20 engineered features including destination encoding
- **Ensemble Weights**: Optimized based on cross-validation performance

### **Model Training**
```bash
python train_universal_model.py
```

This script:
- Generates synthetic training data
- Trains Prophet model with destination encoding
- Trains scikit-learn ensemble models
- Calculates optimal ensemble weights
- Saves models to `src/models/saved_models/`

## 📊 Performance Benchmarks

### **Regular Queue Performance**
- **Success Rate**: 100%
- **Average Response Time**: 98.1ms
- **Average ETD**: 6.8 minutes
- **Model Usage**: 100% universal AI model

### **Overnight Queue Performance**
- **Success Rate**: 100%
- **Average Response Time**: 43.8ms
- **Average ETD**: 211.1 minutes (3.5 hours)
- **Model Usage**: Mixed strategy (opening time + AI models)

## 🧪 Testing

### **Run Benchmarks**
```bash
# Regular queue benchmark
python benchmark_regular_queue_endpoint.py

# Overnight queue benchmark
python benchmark_overnight_queue_endpoint.py
```

### **Test Endpoints**
```bash
# Test regular queue
curl -X POST http://localhost:8000/api/v1/etd/predict \
  -H "Content-Type: application/json" \
  -d '{"destination_id": "tunis-main-station", "seats_needed": 2}'

# Test overnight queue
curl -X POST http://localhost:8000/api/v1/etd/predict-overnight \
  -H "Content-Type: application/json" \
  -d '{"destination_id": "gafsa-main-station", "seats_needed": 2}'
```

## 📁 Project Structure

```
eta_prediction_service/
├── src/
│   ├── api/
│   │   └── etd_api.py              # FastAPI endpoints
│   ├── models/
│   │   ├── etd_calculator.py       # Main ETD calculator
│   │   ├── universal_etd_model.py   # Universal AI model
│   │   ├── overnight_etd_calculator.py  # Overnight calculator
│   │   └── enhanced_ai_model.py     # Legacy enhanced model
│   ├── utils/
│   │   └── database.py              # Database utilities
│   └── main.py                     # Application entry point
├── config/
│   └── database.py                 # Database configuration
├── train_universal_model.py        # Model training script
├── benchmark_*.py                  # Benchmark scripts
├── requirements.txt                # Python dependencies
├── start_service.sh               # Service startup script
└── README.md                      # This file
```

## 🔧 Configuration

### **Database Configuration**
Edit `config/database.py` to configure your PostgreSQL connection:

```python
DATABASE_URL = "postgresql://username:password@localhost:5432/database_name"
```

### **Environment Variables**
```bash
# Database
DATABASE_URL=postgresql://user:pass@localhost:5432/db

# Service
HOST=0.0.0.0
PORT=8000

# Model paths
MODEL_BASE_PATH=src/models/saved_models
```

## 🚀 Deployment

### **Using Docker**
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["python", "src/main.py", "--mode", "api", "--host", "0.0.0.0", "--port", "8000"]
```

### **Using Systemd**
```bash
# Create service file
sudo nano /etc/systemd/system/etd-prediction.service

# Start service
sudo systemctl enable etd-prediction
sudo systemctl start etd-prediction
```

## 📈 Monitoring

### **Health Check**
```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "timestamp": "2025-09-01T08:30:00Z",
  "version": "1.0.0",
  "models_cached": 1,
  "database_connected": true
}
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

For support and questions:
- Create an issue in the GitHub repository
- Check the documentation in the `/docs` folder
- Review the benchmark reports for performance insights

---

**Built with ❤️ for intelligent transportation systems**