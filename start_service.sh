#!/bin/bash

# ETD Prediction Service Startup Script
# This script starts the ETD prediction service with proper configuration

echo "🚀 Starting ETD Prediction Service..."

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 is not installed or not in PATH"
    exit 1
fi

# Check if virtual environment exists
if [ ! -d ".venv" ]; then
    echo "⚠️  Virtual environment not found. Creating one..."
    python3 -m venv .venv
fi

# Activate virtual environment
echo "📦 Activating virtual environment..."
source .venv/bin/activate

# Install dependencies if requirements.txt exists
if [ -f "requirements.txt" ]; then
    echo "📥 Installing dependencies..."
    pip install -r requirements.txt
fi

# Check if models directory exists
if [ ! -d "src/models/saved_models" ]; then
    echo "🤖 Models directory not found. Creating..."
    mkdir -p src/models/saved_models
fi

# Start the service
echo "🎯 Starting ETD Prediction Service on http://0.0.0.0:8000"
echo "📊 Health check: http://0.0.0.0:8000/health"
echo "📚 API docs: http://0.0.0.0:8000/docs"
echo ""
echo "Press Ctrl+C to stop the service"
echo ""

# Run the service
python3 src/main.py --mode api --host 0.0.0.0 --port 8000 