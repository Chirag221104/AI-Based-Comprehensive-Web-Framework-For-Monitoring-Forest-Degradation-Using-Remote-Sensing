"""
Visualization utilities for Landsat GeoTIFF display.
Handles Landsat swath orientation correction for straight display.

The diagonal appearance of Landsat imagery is due to the satellite's orbital path
(~9 degrees from true north), NOT a rotated GeoTransform. The transform is 
axis-aligned, but the valid data forms a diagonal parallelogram.

This module provides functions to detect and correct this swath orientation.
"""

import os
import glob
import rasterio
import numpy as np
from scipy import ndimage
from scipy.ndimage import binary_dilation
from rasterio.enums import Resampling

# Landsat 8/9 orbit inclination causes a consistent swath tilt
# For path 137, row 045 (Sundarbans region), the tilt is approximately 8-10 degrees
# This is a fixed value based on satellite orbital mechanics
LANDSAT_SWATH_ANGLE = 9.0  # degrees clockwise from vertical


def calculate_swath_angle_from_mask(data: np.ndarray) -> float:
    """
    Calculate the orientation angle of Landsat swath from the nodata boundary.
    
    Uses edge detection on the nodata mask to find the swath boundary orientation.
    
    Args:
        data: 2D numpy array with NaN or 0 for nodata
        
    Returns:
        Rotation angle in degrees needed to make swath vertical
    """
    try:
        # Create nodata mask - check both NaN and 0
        if np.any(np.isnan(data)):
            nodata_mask = np.isnan(data)
        else:
            # For non-NaN data, find border pixels (likely 0)
            # Get values from the edges of the image
            edge_vals = np.concatenate([
                data[0, :], data[-1, :], data[:, 0], data[:, -1]
            ])
            # Most common edge value is likely nodata
            unique, counts = np.unique(edge_vals[~np.isnan(edge_vals)], return_counts=True)
            if len(unique) > 0:
                nodata_val = unique[np.argmax(counts)]
                nodata_mask = (data == nodata_val)
            else:
                return LANDSAT_SWATH_ANGLE  # Default
        
        # Check if there's enough nodata to detect boundary
        nodata_ratio = nodata_mask.sum() / nodata_mask.size
        if nodata_ratio < 0.05 or nodata_ratio > 0.95:
            # Not enough contrast - use default Landsat angle
            return LANDSAT_SWATH_ANGLE
        
        # Downsample for speed
        scale = max(1, max(data.shape) // 500)
        mask_small = (~nodata_mask)[::scale, ::scale]  # valid data mask
        
        if mask_small.sum() < 100:
            return LANDSAT_SWATH_ANGLE
        
        # Find edge pixels of valid data
        dilated = binary_dilation(mask_small, iterations=2)
        edges = dilated & ~mask_small
        
        if edges.sum() < 50:
            return LANDSAT_SWATH_ANGLE
        
        y_coords, x_coords = np.where(edges)
        
        if len(y_coords) < 50:
            return LANDSAT_SWATH_ANGLE
        
        # PCA to find principal axis
        coords = np.vstack([x_coords - x_coords.mean(), 
                           y_coords - y_coords.mean()])
        cov_matrix = np.cov(coords)
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        major_axis = eigenvectors[:, np.argmax(eigenvalues)]
        
        # Calculate angle from vertical
        angle_from_vertical = np.degrees(np.arctan2(major_axis[0], major_axis[1]))
        rotation_needed = -angle_from_vertical
        
        # Normalize to Landsat-reasonable range (typically 5-15 degrees)
        if abs(rotation_needed) > 45:
            if rotation_needed > 45:
                rotation_needed -= 90
            else:
                rotation_needed += 90
        
        # Sanity check - Landsat swaths are typically 8-15 degrees
        if abs(rotation_needed) < 3:
            return LANDSAT_SWATH_ANGLE
        
        return rotation_needed
        
    except Exception as e:
        print(f"Swath angle calculation failed: {e}")
        return LANDSAT_SWATH_ANGLE


from rasterio.warp import reproject, Resampling

def apply_cloud_mask(data_array: np.ndarray, folder_path: str, 
                    reference_transform=None, reference_crs=None) -> np.ndarray:
    """
    Apply cloud mask using the QA_PIXEL band from original folder.
    Smartly reprojects QA band to match data_array geometry if transforms are provided.
    Masks: Cloud ONLY (Bit 3).
    """
    try:
        # Find QA_PIXEL band
        qa_files = glob.glob(os.path.join(folder_path, "*_QA_PIXEL.TIF")) + \
                  glob.glob(os.path.join(folder_path, "*_QA_PIXEL.tif"))
        
        if not qa_files:
            return data_array
        
        with rasterio.open(qa_files[0]) as src:
            qa = np.zeros(data_array.shape, dtype=src.read(1).dtype)
            
            # If we have georeferencing info, use smart reprojection
            if reference_transform is not None and reference_crs is not None:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=qa,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=reference_transform,
                    dst_crs=reference_crs,
                    resampling=Resampling.nearest
                )
            else:
                # Fallback: Naive resize (Only works if no rotation/crop occurred)
                qa = src.read(1, out_shape=data_array.shape, resampling=Resampling.nearest)
        
        # Landsat 8-9 C2 L2 QA_PIXEL bitmask:
        # Bit 1: Dilated Cloud
        # Bit 2: Cirrus
        # Bit 3: Cloud
        # Bit 4: Cloud Shadow
        # We now use all cloud-related bits for maximum reliability
        mask_bits = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)
        mask = (qa & mask_bits) > 0
        
        # FAILSAFE: If mask covers >90% of the image, skip masking
        # This prevents valid scenes from being completely removed due to aggressive QA bits
        mask_coverage = np.sum(mask) / mask.size
        if mask_coverage > 0.90:
            return data_array

        # Mask the data
        masked_data = data_array.copy()
        masked_data[mask] = np.nan
        return masked_data
        
    except Exception as e:
        print(f"Cloud masking failed for {folder_path}: {e}")
        return data_array


def read_warped_image(file_path: str, straighten_swath: bool = False, 
                      max_size: int = 2000, rotation_angle: float = None,
                      cloud_mask: bool = False, folder_path: str = None) -> np.ndarray:
    """
    Read a Landsat GeoTIFF and optionally straighten the diagonal swath.
    
    For performance, large images are downsampled before rotation.
    
    Args:
        file_path: Path to the GeoTIFF file
        straighten_swath: If True, rotates image to make swath vertical
        max_size: Maximum dimension for processing (larger images are downsampled)
        rotation_angle: Fixed rotation angle to use (if None, auto-detect or use default)
        
    Returns:
        Numpy array (float32) with NaNs for nodata
    """
    try:
        with rasterio.open(file_path) as src:
            # Read the data
            data = src.read(1).astype(np.float32)
            nodata = src.nodata if src.nodata is not None else 0
            
            # Capture georeference info
            src_transform = src.transform
            src_crs = src.crs
            original_shape = data.shape
            
            # Convert nodata to NaN for transparency
            data[data == nodata] = np.nan
            
            # --- RADIOMETRIC SCALING (Landsat C2 L2 Surface Reflectance) ---
            # Formula: Reflectance = DN * 0.0000275 - 0.2
            # Only apply if values look like raw DNs (typically > 100)
            if np.nanmax(data) > 100:
                data = data * 0.0000275 - 0.2
                # Clip to physical range [0, 1] allowing some margin for atmospheric correction artifacts
                data = np.clip(data, 0, 1.2)
            
            # --- CRITICAL FIX: Apply Cloud Masking BEFORE Downsampling/Rotation ---
            # This ensures pixel-perfect alignment with the QA band
            if cloud_mask and folder_path:
                try:
                    # We pass the original transform/crs to be safe, though 
                    # for full-res data it should match 1:1 without reprojection.
                    data = apply_cloud_mask(data, folder_path, 
                                          reference_transform=src_transform, 
                                          reference_crs=src_crs)
                except Exception as e:
                    print(f"Cloud masking failed: {e}")
            
            # Downsample if too large (for performance)
            downsampled = False
            if max(data.shape) > max_size:
                scale = max(data.shape) / max_size
                step = int(scale)
                data = data[::step, ::step]
                downsampled = True
            
            if straighten_swath:
                # Use provided angle, or calculate from data, or use default
                if rotation_angle is not None:
                    angle = rotation_angle
                else:
                    angle = calculate_swath_angle_from_mask(data)
                
                if abs(angle) > 1.0:
                    # Rotate the image
                    data = ndimage.rotate(
                        data, 
                        angle, 
                        reshape=True, 
                        order=1, 
                        cval=np.nan,
                        mode='constant'
                    )
                    
                    # Crop to valid data bounds
                    data = crop_to_valid_bounds(data)
            
            return data
            
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return np.array([[np.nan]])


def crop_to_valid_bounds(data: np.ndarray, margin: int = 5) -> np.ndarray:
    """
    Crop array to bounding box of valid (non-NaN) data.
    """
    try:
        valid_mask = ~np.isnan(data)
        rows_with_data = np.any(valid_mask, axis=1)
        cols_with_data = np.any(valid_mask, axis=0)
        
        if not np.any(rows_with_data) or not np.any(cols_with_data):
            return data
        
        row_indices = np.where(rows_with_data)[0]
        col_indices = np.where(cols_with_data)[0]
        
        y_min = max(0, row_indices[0] - margin)
        y_max = min(data.shape[0], row_indices[-1] + margin + 1)
        x_min = max(0, col_indices[0] - margin)
        x_max = min(data.shape[1], col_indices[-1] + margin + 1)
        
        return data[y_min:y_max, x_min:x_max]
        
    except Exception as e:
        print(f"Crop failed: {e}")
        return data


def read_raw_image(file_path: str) -> np.ndarray:
    """
    Read GeoTIFF without any rotation correction.
    """
    try:
        with rasterio.open(file_path) as src:
            data = src.read(1).astype(np.float32)
            nodata = src.nodata if src.nodata is not None else 0
            data[data == nodata] = np.nan
            
            # Apply scaling
            if np.nanmax(data) > 100:
                data = data * 0.0000275 - 0.2
                data = np.clip(data, 0, 1.2)
                
            return data
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return np.array([[np.nan]])
