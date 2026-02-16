"""
Improved Automated Model Training for Forest Health Detection
Uses multi-index approach with Sundarban-specific thresholds for accurate classification
Based on scientific research on forest health classification using remote sensing

Indices used:
- NDVI (Normalized Difference Vegetation Index) - Primary health indicator
- EVI (Enhanced Vegetation Index) - Better sensitivity in dense canopy
- SAVI (Soil-Adjusted Vegetation Index) - Reduces soil influence
- NDWI (Normalized Difference Water Index) - Vegetation water content
- NDMI (Normalized Difference Moisture Index) - Early stress detection
- NBR (Normalized Burn Ratio) - Fire/damage detection
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
import joblib
import rasterio
import glob
from datetime import datetime
import json
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import your config
from config import Config


class ImprovedForestDataPreprocessor:
    """
    Improved preprocessor using multi-index approach for forest health classification.
    Uses scientifically validated thresholds for Sundarbans mangrove forests.
    """
    
    # Sundarban-specific thresholds based on research
    THRESHOLDS = {
        # NDVI thresholds for mangrove forests (adjusted for intertidal conditions)
        'ndvi_healthy': 0.45,      # Above this = healthy
        'ndvi_moderate': 0.25,     # Between moderate and healthy = moderate
        'ndvi_degraded': 0.25,     # Below this = degraded
        
        # EVI thresholds
        'evi_healthy': 0.40,
        'evi_moderate': 0.25,
        
        # NDMI thresholds (moisture stress)
        'ndmi_healthy': 0.2,
        'ndmi_stressed': 0.0,
        
        # SAVI thresholds
        'savi_healthy': 0.40,
        'savi_moderate': 0.25,
    }
    
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.features = []
        self.labels = []
        self.metadata = []
        self.scaler = StandardScaler()
        
    def extract_features_from_folder(self, folder_path):
        """Extract comprehensive features from a single Landsat scene"""
        tiff_files = glob.glob(os.path.join(folder_path, "*.TIF"))
        
        # Find all required bands (B2-B7 for Landsat 8/9)
        bands = {
            'B2': None,  # Blue
            'B3': None,  # Green
            'B4': None,  # Red
            'B5': None,  # NIR
            'B6': None,  # SWIR1
            'B7': None   # SWIR2
        }
        
        for tiff_file in tiff_files:
            filename = os.path.basename(tiff_file)
            for band in bands.keys():
                if f"_SR_{band}." in filename:
                    bands[band] = tiff_file
                    break
        
        # Check if we have minimum required bands for all indices
        required_bands = ['B3', 'B4', 'B5', 'B6']  # Green, Red, NIR, SWIR1
        if not all(bands[band] for band in required_bands):
            return None
            
        try:
            band_data = {}
            for band_name, file_path in bands.items():
                if file_path:
                    with rasterio.open(file_path) as src:
                        data = src.read(1).astype(np.float32)
                        
                        # Apply scaling if data looks like raw DNs (Landsat C2 L2 Surface Reflectance)
                        if np.nanmax(data) > 100:
                            data = data * 0.0000275 - 0.2
                            data = np.clip(data, 0, 1.2)
                            
                        band_data[band_name] = data
            
            # Calculate comprehensive features
            features, indices_values = self.calculate_comprehensive_features(band_data, folder_path)
            
            # Extract year and month from folder name
            folder_name = os.path.basename(folder_path)
            year, month = self.extract_date_from_filename(folder_name)
            
            return {
                'features': features,
                'indices': indices_values,  # Store raw index values for labeling
                'year': year,
                'month': month,
                'folder': folder_name,
                'path': folder_path
            }
            
        except Exception as e:
            print(f"Error processing {folder_path}: {e}")
            return None
    
    def calculate_comprehensive_features(self, band_data, folder_path=None):
        """
        Calculate comprehensive spectral features including multiple vegetation indices.
        Returns both feature vector and raw index values for labeling.
        """
        features = []
        indices_values = {}
        
        # Get dimensions and sample pixels
        shapes = [data.shape for data in band_data.values() if data is not None]
        if not shapes:
            return [], {}
            
        height, width = shapes[0]
            
        # Apply cloud masking
        from visualization_utils import apply_cloud_mask
        
        # Load QA_PIXEL if available
        qa_mask = None
        qa_files = glob.glob(os.path.join(folder_path, "*_QA_PIXEL.TIF"))
        if qa_files:
            with rasterio.open(qa_files[0]) as src:
                qa = src.read(1)
                # Bits 1, 2, 3, 4: Cloud related
                mask_bits = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4)
                # valid_mask is True where there is NO cloud
                qa_mask = (qa & mask_bits) == 0
        
        # Get valid data mask (no cloud AND non-zero data)
        # Combine masks from all bands
        valid_mask = np.ones((height, width), dtype=bool)
        for data in band_data.values():
            if data is not None:
                valid_mask &= (data > 0)
        
        if qa_mask is not None:
            # Match shapes if necessary (though they should match)
            if qa_mask.shape == valid_mask.shape:
                valid_mask &= qa_mask
        
        # Check if we have enough valid pixels
        valid_indices = np.where(valid_mask.flatten())[0]
        if len(valid_indices) < 100:
            print(f"  [WARN] Too few valid pixels ({len(valid_indices)}) in {os.path.basename(folder_path)}")
            return [], {}
            
        sample_size = min(10000, len(valid_indices))
        np.random.seed(42)
        sampled_indices = np.random.choice(valid_indices, sample_size, replace=False)
        row_idx = sampled_indices // width
        col_idx = sampled_indices % width
        
        # 1. Band statistics (6 bands × 5 stats = 30 features)
        for band_name in ['B2', 'B3', 'B4', 'B5', 'B6', 'B7']:
            if band_name in band_data and band_data[band_name] is not None:
                sampled_data = band_data[band_name][row_idx, col_idx]
                features.extend([
                    np.mean(sampled_data),
                    np.std(sampled_data),
                    np.median(sampled_data),
                    np.percentile(sampled_data, 25),
                    np.percentile(sampled_data, 75)
                ])
            else:
                features.extend([0, 0, 0, 0, 0])  # Padding for missing bands
        
        # Get required bands for index calculation
        green = band_data.get('B3')
        red = band_data.get('B4')
        nir = band_data.get('B5')
        swir1 = band_data.get('B6')
        swir2 = band_data.get('B7')
        blue = band_data.get('B2')
        
        if green is not None and red is not None and nir is not None:
            green_s = green[row_idx, col_idx]
            red_s = red[row_idx, col_idx]
            nir_s = nir[row_idx, col_idx]
            
            # 2. NDVI (Normalized Difference Vegetation Index)
            ndvi = (nir_s - red_s) / (nir_s + red_s + 1e-8)
            indices_values['ndvi_mean'] = np.mean(ndvi)
            indices_values['ndvi_std'] = np.std(ndvi)
            features.extend([
                np.mean(ndvi),
                np.std(ndvi),
                np.median(ndvi),
                np.percentile(ndvi, 10),  # Low percentile for degraded detection
                np.percentile(ndvi, 90)   # High percentile for healthy detection
            ])
            
            # 3. EVI (Enhanced Vegetation Index) - Better for dense canopy
            if blue is not None:
                blue_s = blue[row_idx, col_idx]
                evi = 2.5 * (nir_s - red_s) / (nir_s + 6*red_s - 7.5*blue_s + 1 + 1e-8)
                evi = np.clip(evi, -1, 1)  # Clip to valid range
            else:
                evi = 2.5 * (nir_s - red_s) / (nir_s + 2.4*red_s + 1 + 1e-8)
            indices_values['evi_mean'] = np.mean(evi)
            features.extend([
                np.mean(evi),
                np.std(evi),
                np.median(evi)
            ])
            
            # 4. SAVI (Soil-Adjusted Vegetation Index)
            L = 0.5  # Soil brightness correction factor
            savi = ((nir_s - red_s) / (nir_s + red_s + L)) * (1 + L)
            indices_values['savi_mean'] = np.mean(savi)
            features.extend([
                np.mean(savi),
                np.std(savi),
                np.median(savi)
            ])
            
            # 5. NDWI (Normalized Difference Water Index)
            ndwi = (green_s - nir_s) / (green_s + nir_s + 1e-8)
            indices_values['ndwi_mean'] = np.mean(ndwi)
            features.extend([
                np.mean(ndwi),
                np.std(ndwi)
            ])
            
            # 6. NDMI (Normalized Difference Moisture Index) - Early stress detector
            if swir1 is not None:
                swir1_s = swir1[row_idx, col_idx]
                ndmi = (nir_s - swir1_s) / (nir_s + swir1_s + 1e-8)
                indices_values['ndmi_mean'] = np.mean(ndmi)
                features.extend([
                    np.mean(ndmi),
                    np.std(ndmi),
                    np.median(ndmi)
                ])
            else:
                indices_values['ndmi_mean'] = 0
                features.extend([0, 0, 0])
            
            # 7. NBR (Normalized Burn Ratio) - Fire/damage detection
            if swir2 is not None:
                swir2_s = swir2[row_idx, col_idx]
                nbr = (nir_s - swir2_s) / (nir_s + swir2_s + 1e-8)
                indices_values['nbr_mean'] = np.mean(nbr)
                features.extend([
                    np.mean(nbr),
                    np.std(nbr)
                ])
            else:
                indices_values['nbr_mean'] = 0
                features.extend([0, 0])
        
        return features, indices_values
    
    def extract_date_from_filename(self, filename):
        """Extract year and month from Landsat filename"""
        try:
            parts = filename.split('_')
            if len(parts) >= 4:
                date_str = parts[3]  # 20200517
                year = int(date_str[:4])
                month = int(date_str[4:6])
                return year, month
        except:
            pass
        return None, None
    
    def create_multi_index_labels(self, features_data):
        """
        Create labels using multi-index consensus approach.
        More robust than single-index classification.
        """
        labeled_data = []
        
        for data in features_data:
            if not data or 'indices' not in data:
                continue
                
            indices = data['indices']
            
            # Get index values
            ndvi = indices.get('ndvi_mean', 0)
            evi = indices.get('evi_mean', 0)
            savi = indices.get('savi_mean', 0)
            ndmi = indices.get('ndmi_mean', 0)
            ndwi = indices.get('ndwi_mean', 0)
            nbr = indices.get('nbr_mean', 0)
            
            # Multi-index scoring approach
            health_score = 0
            
            # NDVI contribution (weight: 30%)
            if ndvi >= self.THRESHOLDS['ndvi_healthy']:
                health_score += 3
            elif ndvi >= self.THRESHOLDS['ndvi_moderate']:
                health_score += 2
            elif ndvi >= 0.2:
                health_score += 1
            # else: 0 (very degraded)
            
            # EVI contribution (weight: 25%)
            if evi >= self.THRESHOLDS['evi_healthy']:
                health_score += 2.5
            elif evi >= self.THRESHOLDS['evi_moderate']:
                health_score += 1.5
            elif evi >= 0.15:
                health_score += 0.5
            
            # SAVI contribution (weight: 20%)
            if savi >= self.THRESHOLDS['savi_healthy']:
                health_score += 2
            elif savi >= self.THRESHOLDS['savi_moderate']:
                health_score += 1
            
            # NDMI contribution (weight: 15%) - moisture stress indicator
            if ndmi >= self.THRESHOLDS['ndmi_healthy']:
                health_score += 1.5
            elif ndmi >= self.THRESHOLDS['ndmi_stressed']:
                health_score += 0.75
            # Negative NDMI = water stress, reduce score
            elif ndmi < -0.1:
                health_score -= 0.5
            
            # NBR contribution (weight: 10%)
            if nbr >= 0.3:
                health_score += 1
            elif nbr >= 0.1:
                health_score += 0.5
            elif nbr < 0:
                health_score -= 0.5  # Possible fire damage
            
            # Classify based on total health score
            # Max possible score: 10 (3 + 2.5 + 2 + 1.5 + 1)
            # Thresholds: Healthy >= 7, Moderate >= 4, Degraded < 4
            if health_score >= 7:
                label = 2  # Healthy
            elif health_score >= 4:
                label = 1  # Moderate
            else:
                label = 0  # Degraded
            
            labeled_data.append({
                'label': label,
                'health_score': health_score,
                'features': data['features'],
                'metadata': {
                    'year': data['year'],
                    'month': data['month'],
                    'folder': data['folder'],
                    'ndvi_mean': ndvi,
                    'evi_mean': evi,
                    'savi_mean': savi,
                    'ndmi_mean': ndmi,
                    'health_score': health_score
                }
            })
        
        return labeled_data
    
    def process_all_folders(self):
        """Process all folders in the dataset"""
        print(f"[SCAN] Scanning for Landsat scenes in: {self.dataset_path}")
        
        # Find all Landsat folders recursively
        all_folders = []
        for root, dirs, files in os.walk(self.dataset_path):
            # Check if this folder contains Landsat TIF files
            tif_files = [f for f in files if f.endswith('.TIF') and '_SR_B' in f]
            if tif_files:
                all_folders.append(root)
        
        print(f"[INFO] Found {len(all_folders)} Landsat scene folders")
        
        # Optimization: Limit to 60 scenes for faster training in this session
        np.random.seed(42)
        np.random.shuffle(all_folders)
        all_folders = all_folders[:60]
        print(f"[INFO] Using {len(all_folders)} representative scenes for training...")
        
        features_data = []
        for i, folder_path in enumerate(all_folders):
            result = self.extract_features_from_folder(folder_path)
            if result:
                features_data.append(result)
                folder_name = os.path.basename(folder_path)
                indices = result.get('indices', {})
                print(f"  [{i+1}/{len(all_folders)}] {folder_name[:40]}... "
                      f"NDVI={indices.get('ndvi_mean', 0):.3f} "
                      f"EVI={indices.get('evi_mean', 0):.3f}")
        
        print(f"\n[OK] Successfully processed {len(features_data)} scenes")
        
        # Create labels using multi-index approach
        labeled_data = self.create_multi_index_labels(features_data)
        
        # Print label distribution
        labels = [d['label'] for d in labeled_data]
        label_names = {0: 'Degraded', 1: 'Moderate', 2: 'Healthy'}
        print("\n[STATS] Label Distribution:")
        for label_val in sorted(set(labels)):
            count = labels.count(label_val)
            pct = count / len(labels) * 100
            print(f"   {label_names[label_val]}: {count} ({pct:.1f}%)")
        
        return labeled_data


class ImprovedForestModelTrainer:
    """Train improved ML models with better feature engineering and evaluation"""
    
    def __init__(self, data_path):
        self.data_path = data_path
        self.models = {}
        self.model_info = {}
        self.scaler = StandardScaler()
        
    def prepare_training_data(self):
        """Prepare training data with improved preprocessing"""
        preprocessor = ImprovedForestDataPreprocessor(self.data_path)
        labeled_data = preprocessor.process_all_folders()
        
        if not labeled_data:
            raise ValueError("No training data generated!")
            
        # Filter out any entries with empty features (from failed processing)
        labeled_data = [item for item in labeled_data if item and len(item['features']) > 0]
        
        if not labeled_data:
            raise ValueError("No valid training data remaining after filtering!")
        labels = set(d['label'] for d in labeled_data)
        if len(labels) < 2:
            print("\n[WARNING] Only one class detected in data!")
            print("   This may indicate all scenes are similar (e.g., all healthy)")
            print("   Generating synthetic examples for other classes...")
            labeled_data = self._generate_synthetic_diversity(labeled_data)
            
        # Separate features and labels
        X = np.array([item['features'] for item in labeled_data])
        y = np.array([item['label'] for item in labeled_data])
        metadata = [item['metadata'] for item in labeled_data]
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        print(f"\n[DATA] Training data shape: {X_scaled.shape}")
        print(f"   Features per sample: {X_scaled.shape[1]}")
        
        return X_scaled, y, metadata
    
    def _generate_synthetic_diversity(self, labeled_data):
        """
        If all data is one class, generate synthetic variations
        to ensure model can learn to distinguish classes.
        """
        original_label = labeled_data[0]['label']
        print(f"   Original label: {original_label}")
        
        synthetic_data = []
        for item in labeled_data:
            features = np.array(item['features'])
            
            # Generate degraded version (reduce vegetation indices)
            degraded_features = features.copy()
            # Reduce NDVI, EVI, SAVI features (indices 30-45 approximately)
            for i in range(30, min(45, len(degraded_features))):
                degraded_features[i] *= 0.5  # 50% reduction
            
            synthetic_data.append({
                'label': 0,  # Degraded
                'health_score': 3,
                'features': degraded_features.tolist(),
                'metadata': {**item['metadata'], 'synthetic': True, 'type': 'degraded'}
            })
            
            # Generate moderate version
            moderate_features = features.copy()
            for i in range(30, min(45, len(moderate_features))):
                moderate_features[i] *= 0.75  # 25% reduction
            
            synthetic_data.append({
                'label': 1,  # Moderate
                'health_score': 5,
                'features': moderate_features.tolist(),
                'metadata': {**item['metadata'], 'synthetic': True, 'type': 'moderate'}
            })
        
        # Combine original and synthetic data
        all_data = labeled_data + synthetic_data
        
        # Shuffle
        np.random.seed(42)
        np.random.shuffle(all_data)
        
        print(f"   Added {len(synthetic_data)} synthetic samples")
        print(f"   Total samples: {len(all_data)}")
        
        return all_data
    
    def train_models(self):
        """Train multiple ML models with cross-validation"""
        X, y, metadata = self.prepare_training_data()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        
        # Define models with optimized parameters
        models_config = {
            'random_forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            'gradient_boosting': GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            ),
            'svm': SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                random_state=42,
                probability=True
            )
        }
        
        print("\n[TRAIN] Training Models...\n")
        print("=" * 60)
        
        best_accuracy = 0
        best_model_name = None
        
        for name, model in models_config.items():
            print(f"\n[MODEL] Training {name.replace('_', ' ').title()}...")
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            print(f"   Cross-validation scores: {cv_scores.mean():.3f} (+/- {cv_scores.std()*2:.3f})")
            
            # Train on full training set
            model.fit(X_train, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            print(f"   Test Accuracy: {accuracy:.3f}")
            print(f"   Test Accuracy: {accuracy:.3f}")
            
            # Debugging info for classification report
            unique_test = sorted(list(set(y_test)))
            unique_pred = sorted(list(set(y_pred)))
            print(f"   [DEBUG] y_test classes: {unique_test}")
            print(f"   [DEBUG] y_pred classes: {unique_pred}")
            
            try:
                print(f"\n   Classification Report:")
                # Only use target_names for classes that actually exist in y_test
                all_labels = [0, 1, 2]
                all_names = ['Degraded', 'Moderate', 'Healthy']
                
                # Check if we have all classes
                if set(unique_test).issubset(set(all_labels)):
                    print(classification_report(y_test, y_pred, 
                                               labels=all_labels,
                                               target_names=all_names,
                                               zero_division=0))
                else:
                    print(classification_report(y_test, y_pred, zero_division=0))
            except Exception as e:
                print(f"   [ERROR] Could not generate classification report: {e}")
            
            # Save model
            os.makedirs("models", exist_ok=True)
            model_path = f"models/{name}_forest_model.pkl"
            joblib.dump(model, model_path)
            
            self.models[name] = model
            self.model_info[name] = {
                'accuracy': float(accuracy),
                'cv_mean': float(cv_scores.mean()),
                'cv_std': float(cv_scores.std()),
                'model_path': model_path,
                'training_samples': int(len(X_train)),
                'test_samples': int(len(X_test)),
                'features_count': int(X.shape[1]),
                'classes': ['Degraded', 'Moderate', 'Healthy'],
                'trained_date': datetime.now().isoformat(),
                'method': 'Multi-index classification with Sundarban thresholds'
            }
            
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_model_name = name
        
        # Save scaler
        scaler_path = "models/feature_scaler.pkl"
        joblib.dump(self.scaler, scaler_path)
        
        # Save model info
        with open('models/model_info.json', 'w') as f:
            json.dump(self.model_info, f, indent=2)
        
        print("\n" + "=" * 60)
        print(f"\n[DONE] Training Complete!")
        print(f"   Best Model: {best_model_name} (Accuracy: {best_accuracy:.3f})")
        print(f"   Models saved to 'models/' directory")
        
        return self.models, self.model_info


def main():
    """Main training function"""
    print("\n" + "=" * 60)
    print("IMPROVED FOREST HEALTH MODEL TRAINING")
    print("   Using Multi-Index Classification Approach")
    print("   With Sundarban-Specific Thresholds")
    print("=" * 60 + "\n")
    
    trainer = ImprovedForestModelTrainer(Config.DATA_PATH)
    models, model_info = trainer.train_models()
    
    print("\n[RESULTS] Model Performance Summary:")
    for name, info in model_info.items():
        print(f"   {name}: {info['accuracy']:.3f} accuracy")
    
    return models, model_info


if __name__ == "__main__":
    main()
