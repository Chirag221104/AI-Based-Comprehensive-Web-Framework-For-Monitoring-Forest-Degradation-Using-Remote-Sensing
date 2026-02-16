# Forest Monitoring Image Viewer Frontend

A Streamlit-based web application for browsing Landsat images from the Sundarban dataset by month and year.

## Features

- 📅 **Month/Year Selection**: Filter images by selecting specific months and years
- 🖼️ **Image Gallery**: View extracted images in a responsive grid layout
- 📊 **File Statistics**: Display metadata and statistics about your Landsat files
- 🔍 **Landsat Parsing**: Automatic parsing of Landsat filenames to extract dates and metadata
- 📋 **File List View**: Detailed list of files with metadata
- 💾 **TAR Extraction**: Automatic extraction of TAR archives for image preview

## Installation

1. **Install Dependencies**:
   ```bash
   cd app
   pip install -r requirements.txt
   ```

2. **Verify Data Path**: 
   Ensure your Landsat data is in the correct location:
   ```
   forest_monitoring_project/data/raw/Dataset1_Sundarban_Landsat8-9_C2L2/
   ```

3. **Run the Application**:
   ```bash
   # Option 1: Using the run script
   python run.py
   
   # Option 2: Direct streamlit command
   streamlit run main.py
   ```

4. **Open in Browser**:
   The application will automatically open at `http://localhost:8501`

## File Structure

```
app/
├── main.py              # Main Streamlit application
├── image_parser.py      # Landsat filename parsing utilities
├── config.py           # Configuration settings
├── requirements.txt    # Python dependencies
├── run.py             # Application runner script
└── README.md          # This file
```

## Usage

### 1. Month/Year Selection
- Use the sidebar to select a year from available years in your dataset
- Choose a month from the available months for that year
- The application will automatically filter files based on your selection

### 2. File List View
- **📋 File List Tab**: Shows all files matching your criteria
- Enable "Show metadata" to see detailed information about each file
- Information includes acquisition date, satellite, sensor, path/row, etc.

### 3. Image Gallery View
- **🖼️ Image Gallery Tab**: Visual preview of extracted images
- Enable "Extract TAR files for preview" in sidebar to see actual images
- Use the "Images per row" slider to adjust grid layout
- ⚠️ **Note**: Extraction may take time and disk space

### 4. Statistics View
- **📊 Statistics Tab**: Overview of your filtered dataset
- Shows total files, file sizes, satellites, sensors, and coverage areas

## Configuration

Edit `config.py` to customize:

- **Data paths**: Change where the application looks for data
- **Display settings**: Modify default images per row, extraction limits
- **File formats**: Add support for additional image formats

### Key Configuration Options:

```python
# Data location
DATA_PATH = "path/to/your/landsat/data"

# Display settings
DEFAULT_IMAGES_PER_ROW = 3
MAX_EXTRACTION_FILES = 20

# Supported formats
SUPPORTED_TAR_FORMATS = ['.tar', '.tar.gz', '.tar.bz2']
SUPPORTED_IMAGE_FORMATS = ['.tif', '.tiff', '.jpg', '.jpeg', '.png']
```

## Landsat Filename Format

The application automatically parses Landsat filenames in this format:
```
LC08_L2SP_137045_20200501_20200820_02_T1.tar
│  │   │    │      │        │        │   │
│  │   │    │      │        │        │   └── Collection Category
│  │   │    │      │        │        └────── Collection Number  
│  │   │    │      │        └─────────────── Processing Date (YYYYMMDD)
│  │   │    │      └──────────────────────── Acquisition Date (YYYYMMDD)
│  │   │    └─────────────────────────────── Path and Row (PPPRRR)
│  │   └──────────────────────────────────── Processing Level
│  └──────────────────────────────────────── Landsat Mission (08, 07, etc.)
└─────────────────────────────────────────── Sensor (LC=OLI/TIRS, LE=ETM+, etc.)
```

## Troubleshooting

### Common Issues:

1. **"No Landsat files found"**:
   - Check that your data is in the correct directory
   - Verify filenames match Landsat naming convention
   - Ensure TAR files are readable

2. **"No valid dates found"**:
   - Verify that filenames contain proper date information
   - Check that files follow Landsat naming convention

3. **Image extraction fails**:
   - Ensure TAR files are not corrupted
   - Check available disk space
   - Try reducing MAX_EXTRACTION_FILES in config.py

4. **Application won't start**:
   - Install all requirements: `pip install -r requirements.txt`
   - Check Python version (3.7+ recommended)
   - Verify Streamlit installation: `streamlit --version`

### Performance Tips:

- **Large datasets**: The application handles large numbers of files efficiently
- **Disk space**: Image extraction creates temporary files; they're cleaned up automatically
- **Memory usage**: Only selected files are processed at once
- **Speed**: File listing is fast; image extraction takes longer

## Development

### Adding New Features:

1. **Custom parsers**: Extend `LandsatParser` class in `image_parser.py`
2. **New visualizations**: Add tabs or pages to `main.py`
3. **Additional formats**: Update `SUPPORTED_*_FORMATS` in `config.py`

### Testing:

```bash
# Test the parser
cd app
python image_parser.py

# Test with sample files
python -c "from image_parser import test_parser; test_parser()"
```

## License

This application is part of the Forest Monitoring Project. Please refer to the main project documentation for licensing information.

## Support

For issues or questions:
1. Check the troubleshooting section above
2. Verify your data structure matches the expected format
3. Ensure all dependencies are properly installed