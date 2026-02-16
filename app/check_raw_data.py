import rasterio
import numpy as np
import glob
import os

folder = "d:/Projects/BE_MAJOR_PROJECT/forest_monitoring_project/data/raw/Dataset1_Sundarban_Landsat8-9_C2L2/LC08_L2SP_137045_20200501_20200820_02_T1"
b5_files = glob.glob(os.path.join(folder, "*_SR_B5.TIF"))
b4_files = glob.glob(os.path.join(folder, "*_SR_B4.TIF"))

if b5_files and b4_files:
    with rasterio.open(b5_files[0]) as src5, rasterio.open(b4_files[0]) as src4:
        dn5 = src5.read(1).astype(np.float32)
        dn4 = src4.read(1).astype(np.float32)
        
        print(f"B5 Mean DN: {np.mean(dn5)}")
        print(f"B4 Mean DN: {np.mean(dn4)}")
        
        # Calculate scaled values
        ref5 = dn5 * 0.0000275 - 0.2
        ref4 = dn4 * 0.0000275 - 0.2
        
        print(f"B5 Mean Ref: {np.mean(ref5)}")
        print(f"B4 Mean Ref: {np.mean(ref4)}")
        
        # Calculate NDVI
        ndvi_raw = (dn5 - dn4) / (dn5 + dn4 + 1e-8)
        ndvi_scaled = (ref5 - ref4) / (ref5 + ref4 + 1e-8)
        
        print(f"NDVI Raw Mean: {np.mean(ndvi_raw)}")
        print(f"NDVI Scaled Mean: {np.mean(ndvi_scaled)}")
else:
    print("Missing B4 or B5")
