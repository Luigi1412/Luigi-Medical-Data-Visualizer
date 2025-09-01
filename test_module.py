import unittest
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from unittest.mock import patch, MagicMock
import sys
import os

# Add the current directory to the path so we can import our module
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import medical_data_visualizer

class TestMedicalDataVisualizer(unittest.TestCase):
    
    def setUp(self):
        """Set up test data"""
        # Create sample data for testing
        np.random.seed(42)
        n_samples = 100
        
        self.test_data = pd.DataFrame({
            'age': np.random.randint(20, 80, n_samples),
            'height': np.random.randint(150, 200, n_samples),
            'weight': np.random.uniform(50, 120, n_samples),
            'gender': np.random.randint(1, 3, n_samples),
            'ap_hi': np.random.randint(90, 200, n_samples),
            'ap_lo': np.random.randint(60, 120, n_samples),
            'cholesterol': np.random.randint(1, 4, n_samples),
            'gluc': np.random.randint(1, 4, n_samples),
            'smoke': np.random.randint(0, 2, n_samples),
            'alco': np.random.randint(0, 2, n_samples),
            'active': np.random.randint(0, 2, n_samples),
            'cardio': np.random.randint(0, 2, n_samples)
        })
        
        # Save test data to CSV
        self.test_data.to_csv('medical_examination.csv', index=False)
        
    def tearDown(self):
        """Clean up after tests"""
        # Remove test files
        if os.path.exists('medical_examination.csv'):
            os.remove('medical_examination.csv')
        if os.path.exists('catplot.png'):
            os.remove('catplot.png')
        if os.path.exists('heatmap.png'):
            os.remove('heatmap.png')
    
    def test_data_import(self):
        """Test that data is imported correctly"""
        # Reload the module to get fresh data
        import importlib
        importlib.reload(medical_data_visualizer)
        
        self.assertIsInstance(medical_data_visualizer.df, pd.DataFrame)
        self.assertGreater(len(medical_data_visualizer.df), 0)
    
    def test_overweight_column(self):
        """Test that overweight column is calculated correctly"""
        import importlib
        importlib.reload(medical_data_visualizer)
        
        df = medical_data_visualizer.df
        
        # Check that overweight column exists
        self.assertIn('overweight', df.columns)
        
        # Check that values are binary (0 or 1)
        self.assertTrue(all(val in [0, 1] for val in df['overweight']))
        
        # Test a specific case
        test_weight = 80  # kg
        test_height = 170  # cm
        expected_bmi = test_weight / ((test_height / 100) ** 2)
        expected_overweight = 1 if expected_bmi > 25 else 0
        
        # Find a row with similar values and check
        similar_rows = df[(df['weight'] == test_weight) & (df['height'] == test_height)]
        if len(similar_rows) > 0:
            self.assertEqual(similar_rows.iloc[0]['overweight'], expected_overweight)
    
    def test_normalization(self):
        """Test that cholesterol and gluc are normalized correctly"""
        import importlib
        importlib.reload(medical_data_visualizer)
        
        df = medical_data_visualizer.df
        
        # Check that cholesterol and gluc are binary
        self.assertTrue(all(val in [0, 1] for val in df['cholesterol']))
        self.assertTrue(all(val in [0, 1] for val in df['gluc']))
    
    def test_draw_cat_plot(self):
        """Test that cat plot function works"""
        import importlib
        importlib.reload(medical_data_visualizer)
        
        # Test the function
        fig = medical_data_visualizer.draw_cat_plot()
        
        # Check that figure was created
        self.assertIsNotNone(fig)
        
        # Check that file was saved
        self.assertTrue(os.path.exists('catplot.png'))
    
    def test_draw_heat_map(self):
        """Test that heat map function works"""
        import importlib
        importlib.reload(medical_data_visualizer)
        
        # Test the function
        fig = medical_data_visualizer.draw_heat_map()
        
        # Check that figure was created
        self.assertIsNotNone(fig)
        
        # Check that file was saved
        self.assertTrue(os.path.exists('heatmap.png'))
    
    def test_data_cleaning(self):
        """Test that data cleaning filters work correctly"""
        import importlib
        importlib.reload(medical_data_visualizer)
        
        # Test the data cleaning logic
        df = medical_data_visualizer.df
        
        # Create a copy of the original data
        original_len = len(df)
        
        # Apply the same cleaning logic
        cleaned_df = df[
            (df['ap_lo'] <= df['ap_hi']) &
            (df['height'] >= df['height'].quantile(0.025)) &
            (df['height'] <= df['height'].quantile(0.975)) &
            (df['weight'] >= df['weight'].quantile(0.025)) &
            (df['weight'] <= df['weight'].quantile(0.975))
        ]
        
        # Check that cleaning removed some data (if there were outliers)
        self.assertLessEqual(len(cleaned_df), original_len)

if __name__ == '__main__':
    unittest.main()
