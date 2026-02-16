@echo off
:: setup_enhanced_system.bat - Complete setup for AI-powered forest monitoring

echo Setting up Enhanced AI Forest Monitoring System
echo ==================================================

:: Check for Python
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo Python not found. Please install Python 3.8 or higher.
    exit /b 1
)

echo Python found

:: Create virtual environment
if not exist venv (
    echo Creating virtual environment...
    python -m venv venv
)

:: Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate

:: Upgrade pip
echo Installing dependencies...
python -m pip install --upgrade pip

:: Core dependencies
python -m pip install "streamlit>=1.28.0"
python -m pip install "fastapi>=0.104.0"
python -m pip install "uvicorn[standard]>=0.24.0"
python -m pip install "requests>=2.31.0"

:: ML and data processing
python -m pip install "scikit-learn>=1.3.0"
python -m pip install "numpy>=1.24.0"
python -m pip install "pandas>=2.0.0"
python -m pip install "matplotlib>=3.7.0"
python -m pip install "seaborn>=0.12.0"

:: Geospatial
python -m pip install "rasterio>=1.3.0"
python -m pip install "pillow>=9.5.0"

:: Additional utilities
python -m pip install "python-multipart>=0.0.6"
python -m pip install "aiofiles>=23.2.0"
python -m pip install "joblib>=1.3.0"

echo Dependencies installed

:: Create directory structure
echo Creating directory structure...
if not exist data mkdir data
if not exist data\raw mkdir data\raw
if not exist data\raw\Dataset1_Sundarban_Landsat8-9_C2L2 mkdir data\raw\Dataset1_Sundarban_Landsat8-9_C2L2
if not exist data\processed mkdir data\processed
if not exist data\processed\rgb mkdir data\processed\rgb
if not exist data\processed\ndvi mkdir data\processed\ndvi
if not exist data\processed\savi mkdir data\processed\savi
if not exist data\processed\evi mkdir data\processed\evi
if not exist data\processed\ndwi mkdir data\processed\ndwi
if not exist data\ml_models mkdir data\ml_models
if not exist data\ml_models\trained_models mkdir data\ml_models\trained_models
if not exist data\ml_models\results mkdir data\ml_models\results
if not exist data\outputs mkdir data\outputs
if not exist data\outputs\maps mkdir data\outputs\maps
if not exist data\outputs\reports mkdir data\outputs\reports

echo Directory structure created

echo Setup completed!
echo.
echo Next Steps:
echo 1. Place your Landsat data in: data\raw\Dataset1_Sundarban_Landsat8-9_C2L2\
echo 2. Train models: python auto_train_models.py
echo 3. Start backend: uvicorn enhanced_backend_api:app --reload
echo 4. Start frontend: streamlit run enhanced_main.py
echo.
echo URLs after starting:
echo    Frontend: http://localhost:8501
echo    Backend API: http://localhost:8000
echo    API Docs: http://localhost:8000/docs

pause
