# Forest Monitoring Project - Complete Implementation Guide

## Project Overview
This project processes Landsat 8/9 satellite data to monitor forest changes in the Sundarban region using NDVI analysis and change detection algorithms. The system identifies deforestation (red), recovery (green), and stable areas (yellow) through time-series analysis.

## Setup Instructions

### 1. Create Project Directory Structure
```bash
mkdir forest_monitoring_project
cd forest_monitoring_project

# Create subdirectories
mkdir -p notebooks src data/raw data/processed data/outputs/maps data/outputs/reports
mkdir -p data/processed/ndvi data/processed/change_maps data/processed/statistics
```

### 2. Install Dependencies
```bash
# Create virtual environment
python -m venv forest_env
source forest_env/bin/activate  # On Windows: forest_env\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### 3. Data Preparation
1. Place your Landsat data in `data/raw/Dataset1_Sundarban_Landsat8-9_C2L2/`
2. Ensure your data structure matches:
   ```
   data/raw/Dataset1_Sundarban_Landsat8-9_C2L2/
   ├── LC08_L2SP_137045_20200501_20200820_02_T1.tar
   ├── LC08_L2SP_137045_20210808_20210819_02_T2.tar
   └── ... (all 185 .tar files)
   ```

### 4. Configuration
1. Review and adjust `config.yaml` parameters:
   - Update data paths if different
   - Modify NDVI thresholds based on your study area
   - Adjust change detection thresholds

## Execution Workflow

### Step 1: Data Exploration
```bash
cd notebooks
jupyter notebook 1_data_exploration.ipynb
```
This notebook will:
- Extract tar files automatically
- Create scene inventory
- Analyze temporal distribution
- Inspect sample data
- Generate RGB and false-color composites

### Step 2: NDVI Extraction
```bash
jupyter notebook 2_ndvi_extraction.ipynb
```
This notebook will:
- Calculate NDVI, EVI, SAVI, NDWI for all scenes
- Generate vegetation classifications
- Create time-series statistics
- Produce seasonal analysis plots

### Step 3: Change Detection
```bash
jupyter notebook 3_change_detection.ipynb
```
This notebook will:
- Compare NDVI between time periods
- Generate change maps with your specified colors:
  - 🔴 Red = Deforestation/Forest loss
  - 🟢 Green = Recovery/Forest gain  
  - 🟡 Yellow = No significant change
- Calculate change statistics
- Create change trend visualizations

### Step 4: Visualization & Reporting
```bash
jupyter notebook 4_visualization.ipynb
```
This notebook will:
- Create comprehensive visualizations
- Generate interactive maps
- Produce summary reports
- Create dashboard plots

## Key Features

### NDVI Calculation
- **Formula**: (NIR - Red) / (NIR + Red)
- **Range**: -1 to +1 (higher values = more vegetation)
- **Additional indices**: EVI, SAVI, NDWI for comprehensive analysis

### Change Detection Algorithm
- **Thresholds** (configurable in config.yaml):
  - Significant deforestation: NDVI decrease > 0.2
  - Significant recovery: NDVI increase > 0.15
  - No change: NDVI change ≤ 0.05

### Visualization Colors
- **Red regions**: Significant forest loss/deforestation
- **Green regions**: Forest recovery/regrowth
- **Yellow regions**: Stable forest cover (no significant change)
- **Blue regions**: Water bodies
- **White regions**: No data/clouds

## File Descriptions

### Core Modules (`src/`)
- **`data_loader.py`**: Handles Landsat data extraction and loading
- **`ndvi_calculator.py`**: Calculates vegetation indices and classifications
- **`change_detector.py`**: Implements change detection algorithms
- **`visualizer.py`**: Creates maps, charts, and reports

### Configuration
- **`config.yaml`**: Central configuration for all parameters
- **`requirements.txt`**: Python dependencies

### Notebooks
- **`1_data_exploration.ipynb`**: Initial data analysis
- **`2_ndvi_extraction.ipynb`**: NDVI calculation pipeline
- **`3_change_detection.ipynb`**: Change detection analysis
- **`4_visualization.ipynb`**: Final visualizations and reporting

## Output Files

### Processed Data
- `data/processed/ndvi/`: NDVI GeoTIFF files for each scene
- `data/processed/change_maps/`: Change detection results
- `data/processed/ndvi_statistics.csv`: Time-series NDVI statistics
- `data/processed/change_statistics.csv`: Change analysis results

### Visualizations
- `data/outputs/maps/`: PNG maps and visualizations
- `data/outputs/reports/`: Summary reports and analysis
- Interactive HTML dashboards

## Customization Options

### Thresholds (in config.yaml)
```yaml
# NDVI classification thresholds
ndvi:
  threshold_healthy: 0.3    # Healthy vegetation threshold
  threshold_sparse: 0.1     # Sparse vegetation threshold

# Change detection sensitivity
change_detection:
  ndvi_decrease_threshold: -0.2   # Deforestation sensitivity
  ndvi_increase_threshold: 0.15   # Recovery sensitivity
  no_change_threshold: 0.05       # Stability threshold
```

### Color Schemes
```yaml
visualization:
  colors:
    deforestation: "#FF0000"  # Red for forest loss
    recovery: "#00FF00"       # Green for forest gain
    no_change: "#FFFF00"      # Yellow for stable areas
```

## Expected Processing Time
- **Data extraction**: 10-30 minutes (185 tar files)
- **NDVI calculation**: 1-3 hours (depends on system specs)
- **Change detection**: 30-60 minutes
- **Visualization**: 15-30 minutes

## Troubleshooting

### Common Issues
1. **Memory errors**: Reduce batch_size in processing loops
2. **Missing bands**: Check band availability in data exploration
3. **Projection errors**: Ensure all scenes have consistent CRS
4. **File path issues**: Verify paths in config.yaml

### Performance Optimization
- Use SSD storage for faster I/O
- Increase RAM for larger batch processing
- Enable multiprocessing in configuration
- Process subsets for testing before full analysis

## Results Interpretation

### NDVI Values
- **0.7-1.0**: Dense, healthy forest
- **0.3-0.7**: Moderate vegetation
- **0.1-0.3**: Sparse vegetation/grassland
- **-0.1-0.1**: Bare soil/urban areas
- **< -0.1**: Water bodies

### Change Map Colors
- **Bright Red**: Severe deforestation (>20% NDVI decrease)
- **Light Red**: Moderate forest loss
- **Yellow**: Stable forest (±5% change)
- **Light Green**: Moderate recovery
- **Bright Green**: Significant reforestation (>15% NDVI increase)

## Next Steps for Analysis
1. **Ground Truth Validation**: Compare results with field data
2. **Seasonal Adjustments**: Account for natural vegetation cycles
3. **Multi-temporal Analysis**: Extend analysis across more years
4. **Hotspot Identification**: Focus on high-change areas
5. **Causal Analysis**: Investigate drivers of forest change

## Support
- Check notebook outputs for detailed error messages
- Review intermediate CSV files for data quality
- Use test scenes for debugging before full processing
- Modify batch sizes based on available system memory

This comprehensive system provides end-to-end forest monitoring capabilities with your specified color-coded change detection outputs.