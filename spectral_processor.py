"""
Standalone Spectral Index Processor
Run this directly to generate SAVI, EVI, NDWI files
"""

import os
import glob
import numpy as np
import rasterio
from pathlib import Path
import argparse
from datetime import datetime

class SpectralIndexProcessor:
    """Process Landsat bands into all spectral indices"""
    
    def __init__(self, data_path: str, output_path: str):
        self.data_path = data_path
        self.output_path = output_path
        
        # Create output directories
        self.index_dirs = {
            'ndvi': os.path.join(output_path, 'ndvi'),
            'savi': os.path.join(output_path, 'savi'), 
            'evi': os.path.join(output_path, 'evi'),
            'ndwi': os.path.join(output_path, 'ndwi')
        }
        
        for dir_path in self.index_dirs.values():
            os.makedirs(dir_path, exist_ok=True)
            print(f"✅ Created directory: {dir_path}")
    
    def calculate_ndvi(self, red_band: np.ndarray, nir_band: np.ndarray) -> np.ndarray:
        """Calculate NDVI: (NIR - RED) / (NIR + RED)"""
        print("🧮 Calculating NDVI...")
        
        # Convert to float64 for better precision
        red = red_band.astype(np.float64)
        nir = nir_band.astype(np.float64)
        
        denominator = nir + red
        
        # Handle division by zero
        ndvi = np.where(denominator != 0, 
                       (nir - red) / denominator,
                       0)
        
        # Clip to valid range
        ndvi = np.clip(ndvi, -1, 1)
        
        print(f"   NDVI range: {np.nanmin(ndvi):.4f} to {np.nanmax(ndvi):.4f}")
        return ndvi.astype(np.float32)
    
    def calculate_savi(self, red_band: np.ndarray, nir_band: np.ndarray, L: float = 0.5) -> np.ndarray:
        """Calculate SAVI: ((NIR - RED) / (NIR + RED + L)) * (1 + L)"""
        print("🧮 Calculating SAVI...")
        
        # Convert to float64 for better precision
        red = red_band.astype(np.float64)
        nir = nir_band.astype(np.float64)
        
        denominator = nir + red + L
        
        # Handle division by zero
        savi = np.where(denominator != 0,
                       ((nir - red) / denominator) * (1 + L),
                       0)
        
        # Clip to valid range
        savi = np.clip(savi, -1, 1)
        
        print(f"   SAVI range: {np.nanmin(savi):.4f} to {np.nanmax(savi):.4f}")
        return savi.astype(np.float32)
    
    def calculate_evi(self, red_band: np.ndarray, nir_band: np.ndarray, blue_band: np.ndarray,
                     G: float = 2.5, C1: float = 6.0, C2: float = 7.5, L: float = 1.0) -> np.ndarray:
        """Calculate EVI: G * ((NIR - RED) / (NIR + C1*RED - C2*BLUE + L))"""
        print("🧮 Calculating EVI...")
        
        # Convert to float64 for better precision
        red = red_band.astype(np.float64)
        nir = nir_band.astype(np.float64)
        blue = blue_band.astype(np.float64)
        
        denominator = nir + C1 * red - C2 * blue + L
        
        # Handle division by zero
        evi = np.where(denominator != 0,
                      G * ((nir - red) / denominator),
                      0)
        
        # Clip to valid range
        evi = np.clip(evi, -1, 1)
        
        print(f"   EVI range: {np.nanmin(evi):.4f} to {np.nanmax(evi):.4f}")
        return evi.astype(np.float32)
    
    def calculate_ndwi(self, green_band: np.ndarray, nir_band: np.ndarray) -> np.ndarray:
        """Calculate NDWI: (GREEN - NIR) / (GREEN + NIR)"""
        print("🧮 Calculating NDWI...")
        
        # Convert to float64 for better precision
        green = green_band.astype(np.float64)
        nir = nir_band.astype(np.float64)
        
        denominator = green + nir
        
        # Handle division by zero
        ndwi = np.where(denominator != 0,
                       (green - nir) / denominator,
                       0)
        
        # Clip to valid range
        ndwi = np.clip(ndwi, -1, 1)
        
        print(f"   NDWI range: {np.nanmin(ndwi):.4f} to {np.nanmax(ndwi):.4f}")
        return ndwi.astype(np.float32)
    
    def find_band_file(self, folder_path: str, band_id: str) -> str:
        """Find a specific band file in a folder"""
        tiff_files = glob.glob(os.path.join(folder_path, "*.TIF")) + \
                    glob.glob(os.path.join(folder_path, "*.tif"))
        
        for tiff_file in tiff_files:
            filename = os.path.basename(tiff_file)
            if f"_SR_{band_id}." in filename or f"_SR_{band_id}_" in filename:
                return tiff_file
        return None
    
    def process_folder(self, folder_path: str, indices: list = None) -> dict:
        """Process all spectral indices for a single folder"""
        if indices is None:
            indices = ['ndvi', 'savi', 'evi', 'ndwi']
        
        folder_name = os.path.basename(folder_path)
        print(f"\n🔍 Processing folder: {folder_name}")
        
        results = {}
        
        # Band requirements for each index
        band_requirements = {
            'ndvi': ['B4', 'B5'],     # Red, NIR
            'savi': ['B4', 'B5'],     # Red, NIR
            'evi': ['B2', 'B4', 'B5'], # Blue, Red, NIR
            'ndwi': ['B3', 'B5']      # Green, NIR
        }
        
        for index_type in indices:
            print(f"\n📊 Processing {index_type.upper()}...")
            
            try:
                # Find required band files
                required_bands = band_requirements[index_type]
                band_files = {}
                
                for band_id in required_bands:
                    band_file = self.find_band_file(folder_path, band_id)
                    if band_file:
                        band_files[band_id] = band_file
                        print(f"   ✅ Found {band_id}: {os.path.basename(band_file)}")
                    else:
                        print(f"   ❌ Missing {band_id}")
                        break
                
                # Check if all required bands found
                if len(band_files) != len(required_bands):
                    missing = set(required_bands) - set(band_files.keys())
                    print(f"   ❌ Skipping {index_type}: Missing bands {missing}")
                    results[index_type] = None
                    continue
                
                # Read bands
                bands = {}
                reference_profile = None
                
                for band_id, file_path in band_files.items():
                    print(f"   📖 Reading {band_id}...")
                    with rasterio.open(file_path) as src:
                        band_data = src.read(1)
                        bands[band_id] = band_data
                        
                        # Store reference profile for output
                        if reference_profile is None:
                            reference_profile = src.profile.copy()
                            print(f"   📐 Image size: {src.width} x {src.height}")
                
                # Calculate spectral index
                if index_type == 'ndvi':
                    result = self.calculate_ndvi(bands['B4'], bands['B5'])
                elif index_type == 'savi':
                    result = self.calculate_savi(bands['B4'], bands['B5'])
                elif index_type == 'evi':
                    result = self.calculate_evi(bands['B4'], bands['B5'], bands['B2'])
                elif index_type == 'ndwi':
                    result = self.calculate_ndwi(bands['B3'], bands['B5'])
                
                # Generate output file path
                output_filename = f"{folder_name}_{index_type.upper()}.tif"
                output_path = os.path.join(self.index_dirs[index_type], output_filename)
                
                # Update profile for output
                reference_profile.update({
                    'count': 1,
                    'dtype': 'float32',
                    'compress': 'lzw',
                    'nodata': None
                })
                
                # Save result
                print(f"   💾 Saving to: {os.path.basename(output_path)}")
                with rasterio.open(output_path, 'w', **reference_profile) as dst:
                    dst.write(result, 1)
                
                # Verify file was created
                if os.path.exists(output_path):
                    file_size = os.path.getsize(output_path) / (1024*1024)  # MB
                    print(f"   ✅ SUCCESS! File size: {file_size:.2f} MB")
                    results[index_type] = output_path
                else:
                    print(f"   ❌ FAILED! File not created")
                    results[index_type] = None
                
            except Exception as e:
                print(f"   ❌ ERROR processing {index_type}: {str(e)}")
                import traceback
                traceback.print_exc()
                results[index_type] = None
        
        return results
    
    def process_all_folders(self, indices: list = None, max_folders: int = None) -> dict:
        """Process all folders in the data directory"""
        print(f"🔍 Scanning data directory: {self.data_path}")
        
        # Find all Landsat folders
        folders = []
        for item in os.listdir(self.data_path):
            item_path = os.path.join(self.data_path, item)
            if os.path.isdir(item_path) and ('LC08' in item or 'LC09' in item):
                folders.append(item_path)
        
        folders.sort()
        print(f"📁 Found {len(folders)} Landsat folders")
        
        if max_folders:
            folders = folders[:max_folders]
            print(f"📋 Processing first {len(folders)} folders")
        
        all_results = {}
        successful_count = 0
        failed_count = 0
        
        for i, folder_path in enumerate(folders, 1):
            folder_name = os.path.basename(folder_path)
            print(f"\n{'='*60}")
            print(f"Processing {i}/{len(folders)}: {folder_name}")
            print(f"{'='*60}")
            
            folder_results = self.process_folder(folder_path, indices)
            all_results[folder_name] = folder_results
            
            # Count successes/failures
            for index_type, result in folder_results.items():
                if result:
                    successful_count += 1
                else:
                    failed_count += 1
        
        # Summary
        print(f"\n{'='*60}")
        print(f"🎉 PROCESSING COMPLETE!")
        print(f"{'='*60}")
        print(f"✅ Successful: {successful_count}")
        print(f"❌ Failed: {failed_count}")
        print(f"📊 Total processed: {len(folders)} folders")
        
        # Show output directories
        print(f"\n📂 Output directories:")
        for index_type, dir_path in self.index_dirs.items():
            file_count = len(glob.glob(os.path.join(dir_path, "*.tif")))
            print(f"   {index_type.upper()}: {file_count} files in {dir_path}")
        
        return all_results

def main():
    """Main function with command line arguments"""
    parser = argparse.ArgumentParser(description='Process Landsat spectral indices')
    
    parser.add_argument('--data-path', 
                       default=r"D:\Projects\BE_MAJOR_PROJECT\forest_monitoring_project\data\raw\Dataset1_Sundarban_Landsat8-9_C2L2",
                       help='Path to raw Landsat data')
    
    parser.add_argument('--output-path',
                       default=r"D:\Projects\BE_MAJOR_PROJECT\forest_monitoring_project\data\processed",
                       help='Path to output processed data')
    
    parser.add_argument('--indices', nargs='+',
                       choices=['ndvi', 'savi', 'evi', 'ndwi'],
                       default=['savi', 'evi', 'ndwi'],
                       help='Spectral indices to process')
    
    parser.add_argument('--max-folders', type=int,
                       help='Maximum number of folders to process (for testing)')
    
    args = parser.parse_args()
    
    print("🌳 Landsat Spectral Index Processor")
    print(f"📂 Data path: {args.data_path}")
    print(f"📤 Output path: {args.output_path}")
    print(f"📊 Indices: {', '.join(args.indices)}")
    
    if not os.path.exists(args.data_path):
        print(f"❌ ERROR: Data path does not exist: {args.data_path}")
        return
    
    # Initialize processor
    processor = SpectralIndexProcessor(args.data_path, args.output_path)
    
    # Process all folders
    results = processor.process_all_folders(args.indices, args.max_folders)
    
    print(f"\n🎯 Processing complete! Check output directories for results.")

if __name__ == "__main__":
    main()