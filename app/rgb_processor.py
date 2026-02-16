
import os
import rasterio
import numpy as np
import matplotlib.pyplot as plt
from rasterio.plot import reshape_as_image
from visualization_utils import read_warped_image

# Standard band combinations for Landsat 8/9
LANDSAT_BAND_COMBINATIONS = {
    'Natural Color': ['B4', 'B3', 'B2'],
    'Color Infrared': ['B5', 'B4', 'B3'],
    'Agriculture': ['B6', 'B5', 'B2'],
    'Healthy Vegetation': ['B5', 'B6', 'B2'],
    'Land/Water': ['B5', 'B6', 'B4']
}

class RGBProcessor:
    """Handles creation and processing of RGB composites."""
    
    def __init__(self, output_dir=None):
        if output_dir:
            self.output_dir = output_dir
            os.makedirs(self.output_dir, exist_ok=True)
            
    def normalize_band(self, band):
        """Normalize band to 0-1 range using 2-98 percentiles"""
        low = np.nanpercentile(band, 2)
        high = np.nanpercentile(band, 98)
        if high != low:
            return np.clip((band - low) / (high - low), 0, 1)
        return np.zeros_like(band)

class RGBViewer:
    """Utilities for viewing RGB images."""
    
    @staticmethod
    def display_rgb_composite(red, green, blue, title="RGB Composite"):
        """Create and display an RGB composite from 3 band arrays."""
        try:
            rgb = np.dstack((red, green, blue))
            
            fig, ax = plt.subplots(figsize=(10, 10))
            ax.imshow(rgb)
            ax.set_title(title)
            ax.axis('off')
            return fig
        except Exception as e:
            print(f"Error creating RGB composite: {e}")
            return None
