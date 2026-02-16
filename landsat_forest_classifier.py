# Enhanced Landsat Forest Classification and Change Detection Pipeline
# Author: BE Major Project - Forest Monitoring System
# Date: October 2025
# Features: Full dataset training, model persistence, comprehensive logging, shape alignment

import os
import glob
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask
from rasterio.plot import show
from rasterio.warp import reproject, Resampling
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
import seaborn as sns
from pathlib import Path
import warnings
import joblib
from datetime import datetime
import json
warnings.filterwarnings('ignore')

class LandsatForestClassifier:
    def __init__(self, base_path):
        self.base_path = base_path
        self.bands_data = {}
        self.spectral_indices = {}
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = []
        self.reference_profile = None
        self.reference_shape = None
        
        # Create output directories
        self.output_dirs = {
        'models': r"D:\Projects\BE_MAJOR_PROJECT\forest_monitoring_project\data\raw\model",
        'results': r"D:\Projects\BE_MAJOR_PROJECT\forest_monitoring_project\data\raw\output",
        'logs': r"D:\Projects\BE_MAJOR_PROJECT\forest_monitoring_project\data\raw\output\logs",
        'cache': r"D:\Projects\BE_MAJOR_PROJECT\forest_monitoring_project\data\raw\output\cache"
    }

        
        for dir_path in self.output_dirs.values():
            os.makedirs(dir_path, exist_ok=True)
        
        # Initialize logging
        self.log_file = os.path.join(self.output_dirs['logs'], f'forest_classification_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
        self.log("Landsat Forest Classifier initialized successfully")
        self.log(f"Base path: {base_path}")
        self.log(f"Output directories created: {list(self.output_dirs.keys())}")

    def log(self, message):
        """Enhanced logging with timestamps"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_message = f"[{timestamp}] {message}"
        print(log_message)
        
        with open(self.log_file, 'a', encoding='utf-8') as f:
            f.write(log_message + '\n')

    def scan_dataset_structure(self):
        """Scan and organize Landsat files by date with enhanced logging"""
        self.log("Starting dataset structure scan...")
        
        # Get all folders (dates)
        date_folders = [f for f in os.listdir(self.base_path)
                       if os.path.isdir(os.path.join(self.base_path, f))]
        date_folders.sort()
        
        self.log(f"Found {len(date_folders)} time periods in dataset")
        
        # Log first 5 and last 5 folders
        if len(date_folders) > 0:
            self.log("First 5 time periods:")
            for folder in date_folders[:5]:
                self.log(f"  - {folder}")
            
            if len(date_folders) > 10:
                self.log(f"  ... and {len(date_folders)-10} more ...")
            
            if len(date_folders) > 5:
                self.log("Last 5 time periods:")
                for folder in date_folders[-5:]:
                    self.log(f"  - {folder}")
        
        # Save dataset info
        dataset_info = {
            'total_scenes': len(date_folders),
            'date_range': f"{date_folders[0]} to {date_folders[-1]}" if date_folders else "No data",
            'scan_timestamp': datetime.now().isoformat(),
            'base_path': self.base_path
        }
        
        info_file = os.path.join(self.output_dirs['logs'], 'dataset_info.json')
        with open(info_file, 'w') as f:
            json.dump(dataset_info, f, indent=2)
        
        self.log(f"Dataset information saved to: {info_file}")
        return date_folders

    def load_band(self, file_path, valid_range=(0, 65535)):
        """Load a single Landsat band with preprocessing and validation"""
        try:
            with rasterio.open(file_path) as src:
                band_data = src.read(1).astype('float32')
                profile = src.profile
                
                # Set reference profile from first successful load
                if self.reference_profile is None:
                    self.reference_profile = profile.copy()
                    self.reference_shape = band_data.shape
                    self.log(f"Reference profile set from: {os.path.basename(file_path)}")
                    self.log(f"Reference shape: {self.reference_shape}")

                # Mask invalid pixels
                band_data = np.where((band_data >= valid_range[0]) &
                                   (band_data <= valid_range[1]),
                                   band_data, np.nan)
                
                return band_data, profile
                
        except Exception as e:
            self.log(f"ERROR loading {file_path}: {e}")
            return None, None

    def get_band_files(self, date_folder):
        """Get all band files for a specific date with validation"""
        folder_path = os.path.join(self.base_path, date_folder)
        
        # Pattern matching for band files
        band_patterns = {
            'B1': '*SR_B1.TIF',
            'B2': '*SR_B2.TIF',
            'B3': '*SR_B3.TIF',
            'B4': '*SR_B4.TIF',  # Red
            'B5': '*SR_B5.TIF',  # NIR
            'B6': '*SR_B6.TIF',  # SWIR1
            'B7': '*SR_B7.TIF',  # SWIR2
            'B10': '*ST_B10.TIF'  # Thermal (if available)
        }

        band_files = {}
        missing_bands = []
        
        for band, pattern in band_patterns.items():
            files = glob.glob(os.path.join(folder_path, pattern))
            if files:
                band_files[band] = files[0]
            else:
                missing_bands.append(band)
        
        if missing_bands:
            self.log(f"Missing bands in {date_folder}: {missing_bands}")
        
        self.log(f"Found {len(band_files)} bands in {date_folder}")
        return band_files

    def calculate_spectral_indices(self, bands):
        """Calculate vegetation and water indices with enhanced error handling"""
        indices = {}
        
        # Extract bands safely
        blue = bands.get('B2')
        green = bands.get('B3')
        red = bands.get('B4')
        nir = bands.get('B5')
        swir1 = bands.get('B6')
        swir2 = bands.get('B7')

        # NDVI (Normalized Difference Vegetation Index)
        if red is not None and nir is not None:
            indices['NDVI'] = (nir - red) / (nir + red + 1e-8)
            
        # EVI (Enhanced Vegetation Index)
        if blue is not None and red is not None and nir is not None:
            indices['EVI'] = 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1)
            
        # SAVI (Soil Adjusted Vegetation Index)
        if red is not None and nir is not None:
            L = 0.5  # Soil brightness correction factor
            indices['SAVI'] = ((nir - red) / (nir + red + L)) * (1 + L)
            
        # NDWI (Normalized Difference Water Index)
        if green is not None and nir is not None:
            indices['NDWI'] = (green - nir) / (green + nir + 1e-8)
            
        # NBR (Normalized Burn Ratio)
        if nir is not None and swir2 is not None:
            indices['NBR'] = (nir - swir2) / (nir + swir2 + 1e-8)

        self.log(f"Calculated {len(indices)} spectral indices: {list(indices.keys())}")
        return indices

    def atmospheric_correction_simple(self, band_data, band_name):
        """Simple atmospheric correction using statistical approach"""
        # Remove outliers (simple approach)
        percentile_1 = np.nanpercentile(band_data, 1)
        percentile_99 = np.nanpercentile(band_data, 99)
        
        # Clip extreme values
        corrected = np.clip(band_data, percentile_1, percentile_99)
        
        # Scale to reflectance (0-1)
        corrected = (corrected - percentile_1) / (percentile_99 - percentile_1)
        
        return corrected

    def cloud_mask_simple(self, bands):
        """Simple cloud masking using spectral thresholds"""
        blue = bands.get('B2')
        green = bands.get('B3')
        red = bands.get('B4')
        nir = bands.get('B5')
        
        if any(band is None for band in [blue, green, red, nir]):
            return None

        # Simple cloud detection thresholds
        cloud_mask = (
            (blue > 0.2) &
            (green > 0.2) &
            (red > 0.2) &
            (nir > 0.2) &
            (blue + green + red > 0.7)
        )
        
        cloud_percentage = np.sum(cloud_mask) / cloud_mask.size * 100
        self.log(f"Cloud coverage: {cloud_percentage:.2f}%")
        
        return cloud_mask

    def align_arrays(self, arr1, arr2):
        """Align two arrays to the same shape by cropping to minimum dimensions"""
        if arr1.shape == arr2.shape:
            return arr1, arr2
            
        self.log(f"Aligning arrays: {arr1.shape} -> {arr2.shape}")
        
        min_rows = min(arr1.shape[0], arr2.shape[0])
        min_cols = min(arr1.shape[1], arr2.shape[1])
        
        aligned_arr1 = arr1[:min_rows, :min_cols]
        aligned_arr2 = arr2[:min_rows, :min_cols]
        
        self.log(f"Arrays aligned to shape: {aligned_arr1.shape}")
        return aligned_arr1, aligned_arr2

    def prepare_training_data(self, date_folders, samples_per_scene=500, use_all_folders=False):
        """Prepare training data from all available folders with progress tracking"""
        self.log("Starting training data preparation...")
        self.log(f"Using {'all' if use_all_folders else 'first 3'} folders for training")
        
        features = []
        labels = []
        feature_names = []
        
        folders_to_use = date_folders if use_all_folders else date_folders[:3]
        total_folders = len(folders_to_use)
        
        for i, date_folder in enumerate(folders_to_use, 1):
            self.log(f"Processing folder {i}/{total_folders}: {date_folder}")
            
            # Get band files
            band_files = self.get_band_files(date_folder)
            if len(band_files) < 4:  # Need at least B2, B3, B4, B5
                self.log(f"Skipping {date_folder} - insufficient bands ({len(band_files)} < 4)")
                continue

            # Load bands
            bands = {}
            for band_name, file_path in band_files.items():
                band_data, profile = self.load_band(file_path)
                if band_data is not None:
                    # Apply atmospheric correction
                    bands[band_name] = self.atmospheric_correction_simple(band_data, band_name)

            if not bands:
                self.log(f"No valid bands loaded for {date_folder}")
                continue

            # Calculate spectral indices
            indices = self.calculate_spectral_indices(bands)
            
            # Create cloud mask
            cloud_mask = self.cloud_mask_simple(bands)

            # Stack all features
            all_features = list(bands.values()) + list(indices.values())
            if not feature_names:  # Set feature names from first valid folder
                feature_names = list(bands.keys()) + list(indices.keys())
                self.log(f"Feature names set: {feature_names}")

            if len(all_features) == 0:
                continue

            # Stack features into array
            feature_stack = np.stack(all_features, axis=0)  # Shape: (n_features, height, width)
            
            # Sample pixels for training
            height, width = feature_stack.shape[1:]
            
            # Create labels based on NDVI thresholds
            ndvi = indices.get('NDVI')
            if ndvi is not None:
                # Forest classification thresholds
                forest_mask = ndvi > 0.5
                water_mask = indices.get('NDWI', np.zeros_like(ndvi)) > 0.3
                
                # Remove clouds from sampling
                if cloud_mask is not None:
                    forest_mask = forest_mask & (~cloud_mask)
                    water_mask = water_mask & (~cloud_mask)

                # Sample forest pixels
                forest_indices = np.where(forest_mask)
                if len(forest_indices[0]) > samples_per_scene // 2:
                    sample_idx = np.random.choice(len(forest_indices[0]), 
                                                samples_per_scene // 2, replace=False)
                    for idx in sample_idx:
                        y, x = forest_indices[0][idx], forest_indices[1][idx]
                        pixel_features = feature_stack[:, y, x]
                        if not np.isnan(pixel_features).any():
                            features.append(pixel_features)
                            labels.append(1)  # Forest

                # Sample non-forest pixels
                non_forest_mask = (~forest_mask) & (~water_mask)
                if cloud_mask is not None:
                    non_forest_mask = non_forest_mask & (~cloud_mask)
                    
                non_forest_indices = np.where(non_forest_mask)
                if len(non_forest_indices[0]) > samples_per_scene // 2:
                    sample_idx = np.random.choice(len(non_forest_indices[0]), 
                                                samples_per_scene // 2, replace=False)
                    for idx in sample_idx:
                        y, x = non_forest_indices[0][idx], non_forest_indices[1][idx]
                        pixel_features = feature_stack[:, y, x]
                        if not np.isnan(pixel_features).any():
                            features.append(pixel_features)
                            labels.append(0)  # Non-forest
            
            current_samples = len(features)
            self.log(f"Completed {date_folder}: Total samples collected so far: {current_samples}")

        if len(features) == 0:
            raise ValueError("No training samples found! Check your data and thresholds.")

        X = np.array(features)
        y = np.array(labels)
        
        self.log(f"Training data preparation completed")
        self.log(f"Final training data shape: {X.shape}")
        self.log(f"Class distribution: {np.bincount(y)}")
        self.log(f"Forest samples: {np.sum(y == 1)}, Non-forest samples: {np.sum(y == 0)}")
        
        # Save training data summary
        training_summary = {
            'total_samples': len(features),
            'feature_count': X.shape[1],
            'class_distribution': {
                'forest': int(np.sum(y == 1)),
                'non_forest': int(np.sum(y == 0))
            },
            'features_used': feature_names,
            'folders_processed': folders_to_use,
            'timestamp': datetime.now().isoformat()
        }
        
        summary_file = os.path.join(self.output_dirs['logs'], 'training_data_summary.json')
        with open(summary_file, 'w') as f:
            json.dump(training_summary, f, indent=2)
        
        return X, y, feature_names

    def train_model(self, X, y, algorithm='random_forest'):
        """Train the classification model with enhanced configuration and saving"""
        self.log(f"Starting model training with {algorithm} algorithm")
        self.log(f"Training data: {X.shape[0]} samples, {X.shape[1]} features")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        self.log(f"Data split - Train: {len(X_train)}, Test: {len(X_test)}")

        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.log("Feature scaling completed")

        # Train model
        if algorithm == 'random_forest':
            self.model = RandomForestClassifier(
                n_estimators=500,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            )
            self.log("Random Forest model configured with 500 estimators")
            
        elif algorithm == 'svm':
            self.model = SVC(
                C=1.0,
                gamma='scale',
                kernel='rbf',
                random_state=42
            )
            self.log("SVM model configured with RBF kernel")

        # Fit model
        training_start = datetime.now()
        self.model.fit(X_train_scaled, y_train)
        training_time = (datetime.now() - training_start).total_seconds()
        
        self.log(f"Model training completed in {training_time:.2f} seconds")

        # Evaluate model
        y_pred = self.model.predict(X_test_scaled)
        
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        self.log("Model Performance Evaluation:")
        self.log(f"Accuracy: {accuracy:.4f}")
        self.log(f"F1-Score: {f1:.4f}")
        
        print("\nClassification Report:")
        report = classification_report(y_test, y_pred, target_names=['Non-Forest', 'Forest'])
        print(report)

        # Feature importance (for Random Forest)
        if algorithm == 'random_forest':
            importance_df = pd.DataFrame({
                'Feature': self.feature_names,
                'Importance': self.model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            print("\nTop 10 Feature Importances:")
            print(importance_df.head(10))
            
            # Save feature importance
            importance_file = os.path.join(self.output_dirs['results'], 'feature_importance.csv')
            importance_df.to_csv(importance_file, index=False)
            self.log(f"Feature importance saved to: {importance_file}")

        # Save trained model and scaler
        model_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_file = os.path.join(self.output_dirs['models'], f'{algorithm}_model_{model_timestamp}.pkl')
        scaler_file = os.path.join(self.output_dirs['models'], f'scaler_{model_timestamp}.pkl')
        
        joblib.dump(self.model, model_file)
        joblib.dump(self.scaler, scaler_file)
        
        self.log(f"Model saved to: {model_file}")
        self.log(f"Scaler saved to: {scaler_file}")
        
        # Save model metadata
        model_metadata = {
            'algorithm': algorithm,
            'training_samples': len(X_train),
            'test_samples': len(X_test),
            'accuracy': float(accuracy),
            'f1_score': float(f1),
            'features': self.feature_names,
            'training_time_seconds': training_time,
            'model_file': model_file,
            'scaler_file': scaler_file,
            'timestamp': datetime.now().isoformat()
        }
        
        metadata_file = os.path.join(self.output_dirs['models'], f'model_metadata_{model_timestamp}.json')
        with open(metadata_file, 'w') as f:
            json.dump(model_metadata, f, indent=2)
            
        self.log(f"Model metadata saved to: {metadata_file}")
        return self.model

    def classify_image(self, date_folder, output_path=None):
        """Classify an entire Landsat image with progress tracking"""
        self.log(f"Starting image classification for {date_folder}")
        
        # Get band files
        band_files = self.get_band_files(date_folder)
        if len(band_files) < 4:
            self.log(f"ERROR: Insufficient bands for classification ({len(band_files)} < 4)")
            return None

        # Load bands
        bands = {}
        for band_name, file_path in band_files.items():
            band_data, profile = self.load_band(file_path)
            if band_data is not None:
                bands[band_name] = self.atmospheric_correction_simple(band_data, band_name)

        if not bands:
            self.log("ERROR: No valid bands loaded for classification")
            return None

        # Calculate spectral indices
        indices = self.calculate_spectral_indices(bands)

        # Stack features
        all_features = list(bands.values()) + list(indices.values())
        feature_stack = np.stack(all_features, axis=0)

        # Reshape for classification
        height, width = feature_stack.shape[1:]
        feature_vector = feature_stack.reshape(feature_stack.shape[0], -1).T

        # Remove pixels with NaN values
        valid_mask = ~np.isnan(feature_vector).any(axis=1)
        valid_features = feature_vector[valid_mask]
        
        valid_pixels = np.sum(valid_mask)
        total_pixels = len(valid_mask)
        
        self.log(f"Valid pixels for classification: {valid_pixels}/{total_pixels} ({100*valid_pixels/total_pixels:.2f}%)")

        if len(valid_features) == 0:
            self.log("ERROR: No valid pixels found for classification")
            return None

        # Scale and predict
        valid_features_scaled = self.scaler.transform(valid_features)
        predictions = self.model.predict(valid_features_scaled)

        # Reshape predictions back to image
        classification_result = np.full((height * width,), -1, dtype=int)
        classification_result[valid_mask] = predictions
        classification_result = classification_result.reshape(height, width)
        
        # Calculate classification statistics
        forest_pixels = np.sum(classification_result == 1)
        non_forest_pixels = np.sum(classification_result == 0)
        
        self.log(f"Classification results for {date_folder}:")
        self.log(f"  Forest pixels: {forest_pixels} ({100*forest_pixels/valid_pixels:.2f}%)")
        self.log(f"  Non-forest pixels: {non_forest_pixels} ({100*non_forest_pixels/valid_pixels:.2f}%)")

        # Save classification result if output path provided
        if output_path:
            # Update profile for output
            profile = self.reference_profile.copy()
            profile.update(dtype=rasterio.uint8, count=1, compress='lzw')
            
            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(classification_result.astype(rasterio.uint8), 1)
            
            self.log(f"Classification result saved to: {output_path}")
        
        return classification_result

    def change_detection(self, date1, date2, output_path=None):
        """Perform change detection between two time periods with shape alignment"""
        self.log(f"Starting change detection: {date1} vs {date2}")

        # Classify both images
        self.log("Classifying first image...")
        classification1 = self.classify_image(date1)
        
        self.log("Classifying second image...")
        classification2 = self.classify_image(date2)

        if classification1 is None or classification2 is None:
            self.log("ERROR: Failed to classify one or both images")
            return None

        # Align arrays to same shape
        if classification1.shape != classification2.shape:
            self.log(f"Aligning classification arrays: {classification1.shape} vs {classification2.shape}")
            classification1, classification2 = self.align_arrays(classification1, classification2)

        # Calculate change matrix
        # 0: No change, 1: Forest loss, 2: Forest gain
        change_map = np.zeros_like(classification1)

        # Forest loss (1->0)
        forest_loss = (classification1 == 1) & (classification2 == 0)
        change_map[forest_loss] = 1

        # Forest gain (0->1)
        forest_gain = (classification1 == 0) & (classification2 == 1)
        change_map[forest_gain] = 2

        # Calculate statistics
        valid_mask = (classification1 >= 0) & (classification2 >= 0)
        total_pixels = np.sum(valid_mask)
        forest_loss_pixels = np.sum(forest_loss)
        forest_gain_pixels = np.sum(forest_gain)
        no_change_pixels = total_pixels - forest_loss_pixels - forest_gain_pixels

        self.log("Change Detection Results:")
        self.log(f"  Total valid pixels: {total_pixels}")
        self.log(f"  No change: {no_change_pixels} ({100*no_change_pixels/total_pixels:.2f}%)")
        self.log(f"  Forest loss: {forest_loss_pixels} ({100*forest_loss_pixels/total_pixels:.2f}%)")
        self.log(f"  Forest gain: {forest_gain_pixels} ({100*forest_gain_pixels/total_pixels:.2f}%)")

        # Save change detection results
        change_stats = {
            'date1': date1,
            'date2': date2,
            'total_pixels': int(total_pixels),
            'no_change_pixels': int(no_change_pixels),
            'forest_loss_pixels': int(forest_loss_pixels),
            'forest_gain_pixels': int(forest_gain_pixels),
            'forest_loss_percentage': float(100*forest_loss_pixels/total_pixels),
            'forest_gain_percentage': float(100*forest_gain_pixels/total_pixels),
            'timestamp': datetime.now().isoformat()
        }
        
        stats_file = os.path.join(self.output_dirs['results'], f'change_detection_{date1}_{date2}.json')
        with open(stats_file, 'w') as f:
            json.dump(change_stats, f, indent=2)
        
        self.log(f"Change detection statistics saved to: {stats_file}")

        # Save change map if output path provided
        if output_path:
            profile = self.reference_profile.copy()
            profile.update(dtype=rasterio.uint8, count=1, compress='lzw')
            
            with rasterio.open(output_path, 'w', **profile) as dst:
                dst.write(change_map.astype(rasterio.uint8), 1)
            
            self.log(f"Change map saved to: {output_path}")

        return change_map

    def visualize_results(self, classification_result, title="Forest Classification", save_path=None):
        """Visualize classification results with enhanced styling"""
        plt.figure(figsize=(12, 8))
        
        # Create colormap
        colors = ['brown', 'green', 'blue']  # Non-forest, Forest, Water/Other
        cmap = plt.matplotlib.colors.ListedColormap(colors)
        
        plt.imshow(classification_result, cmap=cmap, vmin=0, vmax=2)
        plt.colorbar(label='Class', ticks=[0, 1, 2],
                    format=plt.FuncFormatter(lambda x, p: ['Non-Forest', 'Forest', 'Change'][int(x)]))
        plt.title(title, fontsize=14, pad=20)
        plt.axis('off')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.log(f"Visualization saved to: {save_path}")
        
        plt.show()

def main():
    # Initialize classifier
    base_path = r"D:\Projects\BE_MAJOR_PROJECT\forest_monitoring_project\data\raw\Dataset1_Sundarban_Landsat8-9_C2L2"
    classifier = LandsatForestClassifier(base_path)
    
    classifier.log("=== LANDSAT FOREST CLASSIFICATION PIPELINE STARTED ===")
    
    try:
        # Scan dataset
        date_folders = classifier.scan_dataset_structure()
        
        if not date_folders:
            classifier.log("ERROR: No date folders found in dataset")
            return
        
        # Prepare training data from all folders
        classifier.log(f"Preparing training data from {len(date_folders)} folders...")
        X, y, feature_names = classifier.prepare_training_data(date_folders[:10], use_all_folders=False)
        classifier.feature_names = feature_names
        
        # Train model
        classifier.log("Training Random Forest model...")
        model = classifier.train_model(X, y, algorithm='random_forest')
        
        # Classify latest image
        latest_date = date_folders[-1]
        classifier.log(f"Classifying latest image: {latest_date}")
        
        classification_output = os.path.join(classifier.output_dirs['results'], f'classification_{latest_date}.tif')
        classification = classifier.classify_image(latest_date, output_path=classification_output)
        
        # Visualize latest classification
        if classification is not None:
            viz_path = os.path.join(classifier.output_dirs['results'], f'classification_viz_{latest_date}.png')
            classifier.visualize_results(classification, 
                                       f"Forest Classification - {latest_date}", 
                                       save_path=viz_path)
        
        # Perform change detection if multiple dates available
        if len(date_folders) >= 2:
            earliest_date = date_folders[0]
            classifier.log(f"Performing change detection: {earliest_date} to {latest_date}")
            
            change_output = os.path.join(classifier.output_dirs['results'], 
                                       f'change_map_{earliest_date}_{latest_date}.tif')
            change_map = classifier.change_detection(earliest_date, latest_date, 
                                                   output_path=change_output)
            
            # Visualize change map
            if change_map is not None:
                change_viz_path = os.path.join(classifier.output_dirs['results'], 
                                             f'change_viz_{earliest_date}_{latest_date}.png')
                classifier.visualize_results(change_map,
                                           f"Forest Change: {earliest_date} to {latest_date}",
                                           save_path=change_viz_path)
        
        classifier.log("=== PIPELINE COMPLETED SUCCESSFULLY ===")
        classifier.log(f"All outputs saved to: {list(classifier.output_dirs.values())}")
        
    except Exception as e:
        classifier.log(f"CRITICAL ERROR: {str(e)}")
        raise

if __name__ == "__main__":
    main()