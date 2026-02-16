import os
import json
from backend_api_enhanced import AnalysisEngine, ModelManager

# Initialize components
analysis_engine = AnalysisEngine()

# Test scene
test_folder = "d:/Projects/BE_MAJOR_PROJECT/forest_monitoring_project/data/raw/Dataset1_Sundarban_Landsat8-9_C2L2/LC08_L2SP_137045_20200501_20200820_02_T1"

if os.path.exists(test_folder):
    print(f"Analyzing scene: {os.path.basename(test_folder)}")
    result = analysis_engine.analyze_single_forest_scene(test_folder)
    
    print("\n--- ANALYSIS RESULT ---")
    print(f"Classification Summary: {result['analysis_summary']}")
    print(f"Forest Percentage: {result['forest_percentage']:.1f}%")
    print(f"Integrity Check: {json.dumps(result['integrity_check'], indent=2)}")
else:
    print("Test folder not found")
