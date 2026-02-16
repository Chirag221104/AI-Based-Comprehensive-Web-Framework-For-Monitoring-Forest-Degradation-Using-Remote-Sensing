
import os

class Config:
    """Application configuration."""
    
    # Base directory of the application
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    
    # Data directories
    # Check for data in Project Root (sibling to app/)
    PROJECT_ROOT = os.path.dirname(BASE_DIR)
    DATA_PATH_ROOT = os.path.join(PROJECT_ROOT, 'data', 'raw')
    
    if os.path.exists(DATA_PATH_ROOT) and os.path.exists(os.path.join(DATA_PATH_ROOT)):
         DATA_PATH = DATA_PATH_ROOT
         PROCESSED_PATH = os.path.join(PROJECT_ROOT, 'data', 'processed')
    else:
         # Fallback to app/data
         DATA_PATH = os.path.join(BASE_DIR, 'data', 'raw')
         PROCESSED_PATH = os.path.join(BASE_DIR, 'data', 'processed')

    MODELS_PATH = os.path.join(BASE_DIR, 'models')
    
    # Ensure processed directory exists
    os.makedirs(PROCESSED_PATH, exist_ok=True)
    os.makedirs(MODELS_PATH, exist_ok=True)
