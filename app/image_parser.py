
import os
import re
from datetime import datetime
import glob

class LandsatParser:
    """
    Parses Landsat directory structures and filenames.
    """
    def __init__(self, data_path):
        self.data_path = data_path

    def get_all_folders(self):
        """Get all Landsat scene folders in the data directory (recursive)."""
        if not os.path.exists(self.data_path):
            return []
        
        folders = []
        # Walk through directory to find nested Landsat folders
        for root, dirs, files in os.walk(self.data_path):
            for d in dirs:
                # Check for Landsat naming convention (LC08, LC09, LT05, etc.)
                if d.startswith('LC') or d.startswith('LT') or d.startswith('LE'):
                    folders.append(os.path.join(root, d))
        
        return sorted(folders)

    def parse_filename(self, folder_name):
        """
        Parse metadata from Landsat folder/file name.
        Format example: LC08_L2SP_137045_20200501_20200820_02_T1
        """
        parts = folder_name.split('_')
        metadata = {}
        
        if len(parts) >= 4:
            metadata['satellite'] = parts[0]
            metadata['sensor'] = parts[1]
            metadata['path'] = parts[2][:3]
            metadata['row'] = parts[2][3:]
            
            # Date Parsing
            try:
                acquisition_date_str = parts[3]
                date_obj = datetime.strptime(acquisition_date_str, '%Y%m%d')
                metadata['acquisition_date'] = date_obj
                metadata['year'] = date_obj.year
                metadata['month'] = date_obj.month
            except ValueError:
                metadata['acquisition_date'] = None
                metadata['year'] = None
                metadata['month'] = None
                
        return metadata

    def extract_dates_from_folders(self, folders):
        """Extract unique year/month combinations from a list of folders."""
        dates = []
        seen = set()
        
        for folder in folders:
            folder_name = os.path.basename(folder)
            meta = self.parse_filename(folder_name)
            
            if meta.get('year') and meta.get('month'):
                key = (meta['year'], meta['month'])
                if key not in seen:
                    dates.append({'year': meta['year'], 'month': meta['month']})
                    seen.add(key)
        
        return sorted(dates, key=lambda x: (x['year'], x['month']))

    def filter_folders_by_month_year(self, folders, year, month):
        """Filter folders matching a specific year and month."""
        filtered = []
        for folder in folders:
            folder_name = os.path.basename(folder)
            meta = self.parse_filename(folder_name)
            
            if meta.get('year') == year and meta.get('month') == month:
                filtered.append(folder)
        
        return sorted(filtered)

    def beautify_landsat_id(self, landsat_id):
        """
        Convert a cryptic Landsat ID into a human-readable label.
        Example: LC08_L2SP_137045_20200501_... -> Landsat 8 - May 2020 (Path 137, Row 045)
        """
        # Remove extension if present
        name = os.path.splitext(landsat_id)[0]
        # Further clean if it's a product name like _ndvi
        name = name.split('_ndvi')[0].split('_savi')[0].split('_evi')[0].split('_ndwi')[0]
        
        meta = self.parse_filename(name)
        if not meta.get('year') or not meta.get('month'):
            return landsat_id
            
        sat_map = {
            'LC08': 'Landsat 8',
            'LC09': 'Landsat 9',
            'LE07': 'Landsat 7',
            'LT05': 'Landsat 5'
        }
        
        month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        month_name = month_names[meta['month']-1]
        sat_name = sat_map.get(meta['satellite'], meta['satellite'])
        day = meta['acquisition_date'].day
        
        return f"{sat_name} - {month_name} {day}, {meta['year']} (Path {meta['path']}, Row {meta['row']})"
