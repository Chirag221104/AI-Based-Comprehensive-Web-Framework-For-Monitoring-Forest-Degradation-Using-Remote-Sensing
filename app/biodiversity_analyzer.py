
# Biodiversity Analysis Integration Code
# Add this to your existing analysis system

import pandas as pd
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns

class BiodiversityAnalyzer:
    """Analyze biodiversity trends based on NDVI and forest percentage data"""

    def __init__(self, excel_file_path='NDVI_Forest_Area_Summary_Month_wise.xlsx'):
        """Initialize with Excel data file"""
        self.df = pd.read_excel(excel_file_path)
        self.prepare_data()

    def prepare_data(self):
        """Prepare and sort data for analysis"""
        # Sort by Year and Month
        self.df = self.df.sort_values(['Year', 'Month']).reset_index(drop=True)

        # Create date column
        self.df['Date'] = pd.to_datetime(self.df[['Year', 'Month']].assign(day=1))

        # Calculate biodiversity trends
        self.df['Biodiversity_Trend'] = self.calculate_biodiversity_trends()

    def calculate_biodiversity_trends(self):
        """Calculate biodiversity trends based on NDVI and Forest Percentage changes"""
        trends = []

        # Define thresholds
        ndvi_threshold = 0.02  # 2% change in NDVI
        forest_threshold = 0.01  # 1% change in forest percentage

        for i in range(len(self.df)):
            if i == 0:
                trends.append('Baseline')
            else:
                # Calculate changes from previous record
                ndvi_change = self.df.loc[i, 'Mean_NDVI'] - self.df.loc[i-1, 'Mean_NDVI']
                forest_change = self.df.loc[i, 'Forest_Percentage'] - self.df.loc[i-1, 'Forest_Percentage']

                # Determine trend based on both indicators
                if ndvi_change > ndvi_threshold and forest_change > forest_threshold:
                    trends.append('Increasing')
                elif ndvi_change < -ndvi_threshold and forest_change < -forest_threshold:
                    trends.append('Decreasing')
                elif abs(ndvi_change) <= ndvi_threshold and abs(forest_change) <= forest_threshold:
                    trends.append('Stable')
                else:
                    # Mixed signals - prioritize forest percentage
                    if forest_change > forest_threshold:
                        trends.append('Increasing')
                    elif forest_change < -forest_threshold:
                        trends.append('Decreasing')
                    else:
                        trends.append('Stable')

        return trends

    def get_biodiversity_summary(self):
        """Get summary of biodiversity trends"""
        trend_counts = self.df['Biodiversity_Trend'].value_counts()
        trend_percentages = (trend_counts / len(self.df) * 100).round(2)

        return {
            'counts': trend_counts.to_dict(),
            'percentages': trend_percentages.to_dict(),
            'total_records': len(self.df)
        }

    def get_yearly_trends(self):
        """Get biodiversity trends aggregated by year"""
        yearly_data = self.df.groupby(['Year', 'Biodiversity_Trend']).size().unstack(fill_value=0)
        yearly_percentages = yearly_data.div(yearly_data.sum(axis=1), axis=0) * 100
        return yearly_data, yearly_percentages

    def create_trend_visualization(self):
        """Create visualization of biodiversity trends"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))

        # 1. Overall trend distribution
        trend_counts = self.df['Biodiversity_Trend'].value_counts()
        colors = {'Increasing': 'green', 'Stable': 'gold', 'Decreasing': 'red', 'Baseline': 'gray'}
        ax1.pie(trend_counts.values, labels=trend_counts.index, autopct='%1.1f%%',
                colors=[colors.get(label, 'blue') for label in trend_counts.index])
        ax1.set_title('Overall Biodiversity Trend Distribution')

        # 2. Time series of NDVI with trend colors
        trend_colors = {'Increasing': 'green', 'Stable': 'gold', 'Decreasing': 'red', 'Baseline': 'gray'}
        for trend in trend_colors:
            mask = self.df['Biodiversity_Trend'] == trend
            if mask.any():
                ax2.scatter(self.df.loc[mask, 'Date'], self.df.loc[mask, 'Mean_NDVI'], 
                           c=trend_colors[trend], label=trend, alpha=0.7)
        ax2.set_xlabel('Date')
        ax2.set_ylabel('Mean NDVI')
        ax2.set_title('NDVI Time Series by Biodiversity Trend')
        ax2.legend()
        ax2.tick_params(axis='x', rotation=45)

        # 3. Forest percentage vs NDVI with trend colors
        for trend in trend_colors:
            mask = self.df['Biodiversity_Trend'] == trend
            if mask.any():
                ax3.scatter(self.df.loc[mask, 'Mean_NDVI'], self.df.loc[mask, 'Forest_Percentage'], 
                           c=trend_colors[trend], label=trend, alpha=0.7)
        ax3.set_xlabel('Mean NDVI')
        ax3.set_ylabel('Forest Percentage')
        ax3.set_title('Forest Percentage vs NDVI by Trend')
        ax3.legend()

        # 4. Yearly trend counts
        yearly_data, _ = self.get_yearly_trends()
        yearly_data.plot(kind='bar', stacked=True, ax=ax4, 
                        color=[colors.get(col, 'blue') for col in yearly_data.columns])
        ax4.set_xlabel('Year')
        ax4.set_ylabel('Number of Records')
        ax4.set_title('Biodiversity Trends by Year')
        ax4.tick_params(axis='x', rotation=45)
        ax4.legend()

        plt.tight_layout()
        return fig

    def generate_trend_report(self):
        """Generate a comprehensive biodiversity trend report"""
        summary = self.get_biodiversity_summary()
        yearly_data, yearly_percentages = self.get_yearly_trends()

        report = f"""
        BIODIVERSITY TREND ANALYSIS REPORT
        ===================================

        Analysis Period: {self.df['Year'].min()} - {self.df['Year'].max()}
        Total Records Analyzed: {summary['total_records']}

        OVERALL TRENDS:
        ---------------
        • Stable: {summary['counts'].get('Stable', 0)} records ({summary['percentages'].get('Stable', 0)}%)
        • Decreasing: {summary['counts'].get('Decreasing', 0)} records ({summary['percentages'].get('Decreasing', 0)}%)
        • Increasing: {summary['counts'].get('Increasing', 0)} records ({summary['percentages'].get('Increasing', 0)}%)
        • Baseline: {summary['counts'].get('Baseline', 0)} records ({summary['percentages'].get('Baseline', 0)}%)

        KEY FINDINGS:
        -------------
        • Most observations ({summary['percentages'].get('Stable', 0)}%) show stable biodiversity conditions
        • {summary['percentages'].get('Decreasing', 0)}% of observations indicate decreasing biodiversity
        • {summary['percentages'].get('Increasing', 0)}% of observations show improving biodiversity

        RECOMMENDATIONS:
        ----------------
        • Monitor areas showing decreasing trends for conservation interventions
        • Investigate factors contributing to biodiversity improvements in increasing trend areas
        • Maintain current protection measures in stable areas

        METHODOLOGY:
        ------------
        Biodiversity trends determined by analyzing:
        - NDVI changes (threshold: ±2%)
        - Forest percentage changes (threshold: ±1%)
        - Combined indicators for comprehensive assessment
        """

        return report

    def export_enhanced_data(self, filename='enhanced_biodiversity_data.csv'):
        """Export data with biodiversity trends"""
        self.df.to_csv(filename, index=False)
        return filename

# Integration function for existing system
def integrate_biodiversity_analysis(df_or_filepath):
    """
    Integrate biodiversity analysis into existing system

    Parameters:
    -----------
    df_or_filepath : str or pandas.DataFrame
        Either path to Excel file or existing DataFrame

    Returns:
    --------
    dict : Analysis results including enhanced DataFrame and summary
    """
    if isinstance(df_or_filepath, str):
        analyzer = BiodiversityAnalyzer(df_or_filepath)
    else:
        # Create analyzer and use provided DataFrame
        analyzer = BiodiversityAnalyzer()
        analyzer.df = df_or_filepath.copy()
        analyzer.prepare_data()

    # Generate analysis
    summary = analyzer.get_biodiversity_summary()
    report = analyzer.generate_trend_report()

    return {
        'enhanced_dataframe': analyzer.df,
        'summary': summary,
        'report': report,
        'analyzer': analyzer
    }
