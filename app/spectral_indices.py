"""
Spectral Indices Processing Module for Forest Monitoring
Processes Landsat bands into spectral indices (NDVI, SAVI, EVI, NDWI) and visualization
"""

import os
import glob
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.colors import LinearSegmentedColormap
import streamlit as st
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import seaborn as sns
from visualization_utils import read_warped_image, apply_cloud_mask

class SpectralProcessor:
    """Process Landsat bands into spectral indices"""
    
    def __init__(self, output_base_dir: str = "data/processed"):
        self.output_base_dir = output_base_dir
        
        # Create output directories for each index
        self.index_dirs = {
            'ndvi': os.path.join(output_base_dir, 'ndvi'),
            'savi': os.path.join(output_base_dir, 'savi'),
            'evi': os.path.join(output_base_dir, 'evi'),
            'ndwi': os.path.join(output_base_dir, 'ndwi')
        }
        
        for dir_path in self.index_dirs.values():
            os.makedirs(dir_path, exist_ok=True)
    
    def calculate_ndvi(self, red_band: np.ndarray, nir_band: np.ndarray) -> np.ndarray:
        """
        Calculate NDVI: (NIR - RED) / (NIR + RED)
        
        Args:
            red_band: Red band array (B4 for Landsat 8/9)
            nir_band: Near-infrared band array (B5 for Landsat 8/9)
        
        Returns:
            NDVI array with values from -1 to 1
        """
        # Avoid division by zero
        denominator = nir_band + red_band
        ndvi = np.where(denominator != 0, 
                       (nir_band - red_band) / denominator,
                       0)
        
        # Clip to valid NDVI range
        ndvi = np.clip(ndvi, -1, 1)
        return ndvi
    
    def calculate_savi(self, red_band: np.ndarray, nir_band: np.ndarray, L: float = 0.5) -> np.ndarray:
        """
        Calculate SAVI: ((NIR - RED) / (NIR + RED + L)) * (1 + L)
        
        Args:
            red_band: Red band array
            nir_band: Near-infrared band array
            L: Soil brightness correction factor (0.5 for moderate vegetation)
        
        Returns:
            SAVI array
        """
        denominator = nir_band + red_band + L
        savi = np.where(denominator != 0,
                       ((nir_band - red_band) / denominator) * (1 + L),
                       0)
        
        return np.clip(savi, -1, 1)
    
    def calculate_evi(self, red_band: np.ndarray, nir_band: np.ndarray, blue_band: np.ndarray,
                     G: float = 2.5, C1: float = 6.0, C2: float = 7.5, L: float = 1.0) -> np.ndarray:
        """
        Calculate EVI: G * ((NIR - RED) / (NIR + C1*RED - C2*BLUE + L))
        
        Args:
            red_band: Red band array
            nir_band: Near-infrared band array
            blue_band: Blue band array
            G, C1, C2, L: EVI coefficients
        
        Returns:
            EVI array
        """
        denominator = nir_band + C1 * red_band - C2 * blue_band + L
        evi = np.where(denominator != 0,
                      G * ((nir_band - red_band) / denominator),
                      0)
        
        return np.clip(evi, -1, 1)
    
    def calculate_ndwi(self, green_band: np.ndarray, nir_band: np.ndarray) -> np.ndarray:
        """
        Calculate NDWI: (GREEN - NIR) / (GREEN + NIR)
        
        Args:
            green_band: Green band array (B3 for Landsat 8/9)
            nir_band: Near-infrared band array (B5 for Landsat 8/9)
        
        Returns:
            NDWI array with values from -1 to 1
        """
        denominator = green_band + nir_band
        ndwi = np.where(denominator != 0,
                       (green_band - nir_band) / denominator,
                       0)
        
        return np.clip(ndwi, -1, 1)
    
    def process_spectral_index(self, folder_path: str, index_type: str) -> Optional[str]:
        """
        Process a spectral index for a Landsat folder
        
        Args:
            folder_path: Path to Landsat folder
            index_type: Type of index ('ndvi', 'savi', 'evi', 'ndwi')
        
        Returns:
            Path to output file or None if failed
        """
        try:
            # Find required band files
            tiff_files = glob.glob(os.path.join(folder_path, "*.TIF")) + \
                        glob.glob(os.path.join(folder_path, "*.tif"))
            
            band_files = {}
            required_bands = self._get_required_bands(index_type)
            
            for band_id in required_bands:
                for tiff_file in tiff_files:
                    filename = os.path.basename(tiff_file)
                    if f"_SR_{band_id}." in filename or f"_SR_{band_id}_" in filename:
                        band_files[band_id] = tiff_file
                        break
            
            # Check if all required bands are found
            if len(band_files) != len(required_bands):
                missing = set(required_bands) - set(band_files.keys())
                st.warning(f"Missing bands for {index_type}: {missing}")
                return None
            
            # Read bands
            bands = {}
            reference_transform = None
            reference_crs = None
            
            for band_id, file_path in band_files.items():
                with rasterio.open(file_path) as src:
                    data = src.read(1).astype(np.float32)
                    
                    # Apply scaling if data looks like raw DNs (Landsat C2 L2 Surface Reflectance)
                    if np.nanmax(data) > 100:
                        data = data * 0.0000275 - 0.2
                        data = np.clip(data, 0, 1.2)
                        
                    bands[band_id] = data
                    if reference_transform is None:
                        reference_transform = src.transform
                        reference_crs = src.crs
            
            # Calculate the spectral index
            if index_type == 'ndvi':
                result = self.calculate_ndvi(bands['B4'], bands['B5'])
            elif index_type == 'savi':
                result = self.calculate_savi(bands['B4'], bands['B5'])
            elif index_type == 'evi':
                result = self.calculate_evi(bands['B4'], bands['B5'], bands['B2'])
            elif index_type == 'ndwi':
                result = self.calculate_ndwi(bands['B3'], bands['B5'])
            else:
                raise ValueError(f"Unknown index type: {index_type}")
            
            # URGERNT: Apply Cloud Masking
            result = apply_cloud_mask(result, folder_path)
            
            # Generate output filename
            folder_name = os.path.basename(folder_path)
            output_filename = f"{folder_name}_{index_type.upper()}.tif"
            output_path = os.path.join(self.index_dirs[index_type], output_filename)
            
            # Save result
            with rasterio.open(
                output_path,
                'w',
                driver='GTiff',
                height=result.shape[0],
                width=result.shape[1],
                count=1,
                dtype=result.dtype,
                crs=reference_crs,
                transform=reference_transform,
                compress='lzw'
            ) as dst:
                dst.write(result, 1)
            
            return output_path
            
        except Exception as e:
            st.error(f"Error processing {index_type} for {folder_path}: {str(e)}")
            return None
    
    
    def _get_required_bands(self, index_type: str) -> List[str]:
        """Get required bands for each spectral index"""
        requirements = {
            'ndvi': ['B4', 'B5'],  # Red, NIR
            'savi': ['B4', 'B5'],  # Red, NIR
            'evi': ['B2', 'B4', 'B5'],  # Blue, Red, NIR
            'ndwi': ['B3', 'B5']   # Green, NIR
        }
        return requirements.get(index_type, [])
    
    def batch_process_indices(self, data_dir: str, index_types: List[str] = None) -> Dict[str, List[str]]:
        """
        Batch process spectral indices for all folders
        
        Args:
            data_dir: Directory containing Landsat folders
            index_types: List of index types to process
        
        Returns:
            Dictionary mapping index types to lists of output files
        """
        if index_types is None:
            index_types = ['ndvi', 'savi', 'evi', 'ndwi']
        
        processed_files = {index_type: [] for index_type in index_types}
        
        # Find all Landsat folders
        landsat_folders = []
        if os.path.exists(data_dir):
            for item in os.listdir(data_dir):
                item_path = os.path.join(data_dir, item)
                if os.path.isdir(item_path) and item.startswith('LC'):
                    landsat_folders.append(item_path)
        
        total_operations = len(landsat_folders) * len(index_types)
        if total_operations == 0:
            return processed_files
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        operation_count = 0
        
        for folder in landsat_folders:
            folder_name = os.path.basename(folder)
            
            for index_type in index_types:
                status_text.text(f"Processing {folder_name} - {index_type.upper()}")
                
                output_path = self.process_spectral_index(folder, index_type)
                
                if output_path:
                    processed_files[index_type].append(output_path)
                
                operation_count += 1
                progress_bar.progress(operation_count / total_operations)
        
        progress_bar.empty()
        status_text.empty()
        
        return processed_files


class IndexViewer:
    """Display spectral indices in Streamlit"""
    
    @staticmethod
    def get_colormap(index_type: str):
        """Get appropriate professional colormap for each index type"""
        colormaps = {
            'ndvi': plt.cm.RdYlGn,        # Red-Yellow-Green (Standard for vegetation health)
            'savi': plt.cm.RdYlGn,        # Similar health scale
            'evi': plt.cm.RdYlGn,         # Similar health scale
            'ndwi': plt.cm.PuBuGn         # Purple-Blue-Green (Great for water contrast)
        }
        return colormaps.get(index_type.lower(), plt.cm.viridis)
    
    @staticmethod
    def get_value_range(index_type: str) -> Tuple[float, float]:
        """Get standard scientific value range for each index"""
        ranges = {
            'ndvi': (-1.0, 1.0),         # Standard scientific range
            'savi': (-1.0, 1.0),
            'evi': (-1.0, 1.0),
            'ndwi': (-0.5, 0.5)          # Kept tighter for water contrast
        }
        return ranges.get(index_type.lower(), (-1, 1))
    
    @staticmethod
    def display_spectral_index(index_file_path: str, index_type: str, display_name: str = None,
                               cloud_mask: bool = False, folder_path: str = None) -> None:
        """Display a single spectral index file"""
        try:
            # Use read_warped_image with cloud masking support
            index_array = read_warped_image(index_file_path, straighten_swath=False,
                                          cloud_mask=cloud_mask, folder_path=folder_path)
            
            # Create figure
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Get colormap and value range
            cmap = IndexViewer.get_colormap(index_type)
            vmin, vmax = IndexViewer.get_value_range(index_type)
            
            # Display image
            im = ax.imshow(index_array, cmap=cmap, vmin=vmin, vmax=vmax)
            
            # Add colorbar
            cbar = plt.colorbar(im, ax=ax, fraction=0.036, pad=0.04)
            cbar.set_label(f'{index_type.upper()} Value')
            
            # Set title and labels
            filename = os.path.basename(index_file_path)
            title_name = display_name if display_name else filename
            ax.set_title(f'{index_type.upper()} - {title_name}')
            ax.set_xlabel('Pixel X')
            ax.set_ylabel('Pixel Y')
            
            # Display in Streamlit
            st.pyplot(fig)
            plt.close()
            
            # Show statistics
            with st.expander(f"Statistics for {filename}"):
                st.write(f"**Min:** {np.nanmin(index_array):.4f}")
                st.write(f"**Max:** {np.nanmax(index_array):.4f}")
                st.write(f"**Mean:** {np.nanmean(index_array):.4f}")
                st.write(f"**Std:** {np.nanstd(index_array):.4f}")
                
                # Create histogram
                fig_hist, ax_hist = plt.subplots(figsize=(8, 4))
                ax_hist.hist(index_array.flatten(), bins=50, alpha=0.7, 
                           color=cmap(0.7), edgecolor='black')
                ax_hist.set_xlabel(f'{index_type.upper()} Value')
                ax_hist.set_ylabel('Frequency')
                ax_hist.set_title(f'Distribution of {index_type.upper()} Values')
                st.pyplot(fig_hist)
                plt.close()
                    
        except Exception as e:
            st.error(f"Error displaying {index_file_path}: {str(e)}")
    
    @staticmethod
    def display_index_gallery(index_files: List[str], index_type: str, images_per_row: int = 3) -> None:
        """Display multiple spectral index files in a gallery"""
        if not index_files:
            st.info(f"No {index_type} files found")
            return
        
        st.subheader(f"{index_type.upper()} Gallery")
        
        for index_file in index_files:
            IndexViewer.display_spectral_index(index_file, index_type)
    
    @staticmethod
    def create_comparison_view(index_files: List[str], index_type: str) -> None:
        """Create comparison view of multiple spectral index files"""
        if len(index_files) < 2:
            st.warning("Need at least 2 files for comparison")
            return
        
        # Load all files
        index_arrays = []
        filenames = []
        
        for file_path in index_files:
            try:
                index_arrays.append(read_warped_image(file_path))
                filenames.append(os.path.basename(file_path))
            except Exception as e:
                st.error(f"Error loading {file_path}: {str(e)}")
                continue
        
        if len(index_arrays) < 2:
            st.error("Could not load enough files for comparison")
            return
        
        # Create comparison plot
        n_files = len(index_arrays)
        fig, axes = plt.subplots(1, n_files, figsize=(5*n_files, 5))
        
        if n_files == 1:
            axes = [axes]
        
        cmap = IndexViewer.get_colormap(index_type)
        vmin, vmax = IndexViewer.get_value_range(index_type)
        
        for i, (array, filename) in enumerate(zip(index_arrays, filenames)):
            im = axes[i].imshow(array, cmap=cmap, vmin=vmin, vmax=vmax)
            axes[i].set_title(filename, fontsize=10)
            axes[i].axis('off')
        
        # Add shared colorbar
        fig.subplots_adjust(right=0.85)
        cbar_ax = fig.add_axes([0.87, 0.15, 0.02, 0.7])
        cbar = fig.colorbar(im, cax=cbar_ax)
        cbar.set_label(f'{index_type.upper()} Value')
        
        st.pyplot(fig)
        plt.close()


# Utility functions for spectral analysis
def calculate_vegetation_health_metrics(ndvi_array: np.ndarray) -> Dict[str, float]:
    """Calculate vegetation health metrics from NDVI"""
    metrics = {}
    
    # Basic statistics
    metrics['mean_ndvi'] = np.nanmean(ndvi_array)
    metrics['std_ndvi'] = np.nanstd(ndvi_array)
    
    # Vegetation categories
    bare_soil = np.sum((ndvi_array >= -1) & (ndvi_array < 0.1))
    sparse_vegetation = np.sum((ndvi_array >= 0.1) & (ndvi_array < 0.3))
    moderate_vegetation = np.sum((ndvi_array >= 0.3) & (ndvi_array < 0.6))
    dense_vegetation = np.sum((ndvi_array >= 0.6) & (ndvi_array <= 1))
    
    total_pixels = ndvi_array.size
    
    metrics['bare_soil_pct'] = (bare_soil / total_pixels) * 100
    metrics['sparse_veg_pct'] = (sparse_vegetation / total_pixels) * 100
    metrics['moderate_veg_pct'] = (moderate_vegetation / total_pixels) * 100
    metrics['dense_veg_pct'] = (dense_vegetation / total_pixels) * 100
    
    return metrics


def create_vegetation_health_report(ndvi_files: List[str]) -> pd.DataFrame:
    """Create vegetation health report from multiple NDVI files"""
    report_data = []
    
    for ndvi_file in ndvi_files:
        try:
            with rasterio.open(ndvi_file) as src:
                ndvi_array = src.read(1)
                
            metrics = calculate_vegetation_health_metrics(ndvi_array)
            metrics['filename'] = os.path.basename(ndvi_file)
            
            # Extract date from filename if possible
            filename = os.path.basename(ndvi_file)
            if len(filename.split('_')) >= 4:
                date_str = filename.split('_')[3]  # Assuming Landsat naming convention
                try:
                    from datetime import datetime
                    date = datetime.strptime(date_str, '%Y%m%d')
                    metrics['date'] = date.strftime('%Y-%m-%d')
                except:
                    metrics['date'] = 'Unknown'
            else:
                metrics['date'] = 'Unknown'
            
            report_data.append(metrics)
            
        except Exception as e:
            st.warning(f"Could not process {ndvi_file}: {str(e)}")
    
    return pd.DataFrame(report_data)


# Example usage and testing
def test_spectral_processing():
    """Test function for spectral processing"""
    processor = SpectralProcessor()
    
    # Test single folder processing
    test_folder = "data/raw/Dataset1_Sundarban_Landsat8-9_C2L2/LC08_L2SP_137045_20200501_20200820_02_T1"
    
    if os.path.exists(test_folder):
        for index_type in ['ndvi', 'savi', 'evi', 'ndwi']:
            output_path = processor.process_spectral_index(test_folder, index_type)
            print(f"Created {index_type}: {output_path}")
    else:
        print("Test folder not found")


if __name__ == "__main__":
    test_spectral_processing()