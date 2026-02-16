#!/bin/bash
# deployment.sh - Automated deployment script for Forest Monitoring ML System

echo "🌳 Forest Monitoring ML System - Deployment Script"
echo "=================================================="

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.8+ first."
    exit 1
fi

echo "✅ Python 3 found"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
else
    echo "✅ Virtual environment already exists"
fi

# Activate virtual environment
echo "🔧 Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "📦 Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "📦 Installing dependencies..."
pip install -r enhanced_requirements.txt

# Create necessary directories
echo "📁 Creating data directories..."
mkdir -p data/raw/Dataset1_Sundarban_Landsat8-9_C2L2
mkdir -p data/processed/{rgb,ndvi,savi,evi,ndwi}
mkdir -p data/ml_models/trained_models
mkdir -p data/ml_models/results
mkdir -p data/outputs/{maps,reports}

echo "✅ Directory structure created"

# Set permissions
chmod +x *.py

echo "🎉 Deployment completed successfully!"
echo ""
echo "📋 Next Steps:"
echo "1. Place your Landsat data in: data/raw/Dataset1_Sundarban_Landsat8-9_C2L2/"
echo "2. Run the system:"
echo "   • Frontend only: streamlit run enhanced_main.py"
echo "   • With backend:  uvicorn backend_api:app --reload"
echo "3. Access the application at: http://localhost:8501"
echo "4. API docs available at: http://localhost:8000/docs"
echo ""
echo "🔍 For troubleshooting, see ML_README.md"
