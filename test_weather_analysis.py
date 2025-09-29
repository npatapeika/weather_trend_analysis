"""
Unit tests for weather data analysis project
Tests core functions from data_functions, scrapped_data_analysis, and temperature_trend_analysis modules
"""
import unittest
import pandas as pd
import numpy as np
from datetime import datetime
import warnings
from unittest.mock import Mock, patch, MagicMock

# Import modules to test
from data_functions import (
    optimize_dataframe_memory,
    validate_weather_data_schema,
    check_data_quality,
    validate_and_clean_data
)

from scrapped_data_analysis import (
    process_seasonal_weather_data,
    plot_temperature_by_season,
    process_variability_weather_data,
    process_precipitation_data_by_month,
    process_total_precipitation_by_year,
    station_to_city,
    seasons
)

from temperature_trend_analysis import analyze_temperature_trends


class TestDataFunctions(unittest.TestCase):
    """Test suite for data_functions module"""

    def setUp(self):
        """Set up test fixtures"""
        self.sample_df = pd.DataFrame({
            'col_int': [1, 2, 3, 4, 5],
            'col_float': [1.1, 2.2, 3.3, 4.4, 5.5],
            'col_str': ['a', 'b', 'c', 'd', 'e']
        })

    def test_optimize_dataframe_memory(self):
        """Test memory optimization function"""
        # Create DataFrame with large types
        df = pd.DataFrame({
            'small_int': [1, 2, 3, 4, 5],
            'large_float': [1.1, 2.2, 3.3, 4.4, 5.5],
            'category': ['cat1', 'cat2', 'cat1', 'cat2', 'cat1']
        })

        optimized_df = optimize_dataframe_memory(df)

        # Check that optimization doesn't change data
        pd.testing.assert_frame_equal(df[['small_int', 'large_float']],
                                     optimized_df[['small_int', 'large_float']])

        # Check that types are optimized
        self.assertIn(optimized_df['small_int'].dtype, [np.int8, np.int16, np.int32, np.int64])
        self.assertIn(optimized_df['category'].dtype.name, ['category', 'object'])

    def test_validate_weather_data_schema_valid(self):
        """Test schema validation with valid weather data"""
        df = pd.DataFrame({
            'date': ['2020-01-01', '2020-01-02', '2020-01-03'],
            'temperature': [45.5, 48.2, 52.3],
            'humidity': [65, 70, 68],
            'precipitation': [0.0, 0.2, 0.0],
            'station': ['STATION001', 'STATION001', 'STATION001']
        })

        result = validate_weather_data_schema(df)

        self.assertTrue(result['is_valid'])
        self.assertEqual(len(result['errors']), 0)
        self.assertIn('date', result['schema_info']['found_columns'])
        self.assertIn('temperature', result['schema_info']['found_columns'])

    def test_validate_weather_data_schema_empty(self):
        """Test schema validation with empty DataFrame"""
        df = pd.DataFrame()

        result = validate_weather_data_schema(df)

        self.assertFalse(result['is_valid'])
        self.assertIn("DataFrame is empty", result['errors'])

    def test_validate_weather_data_schema_invalid_date(self):
        """Test schema validation with invalid date format"""
        df = pd.DataFrame({
            'date': ['2020-01-01', 'invalid-date', '2020-01-03'],
            'temperature': [45.5, 48.2, 52.3]
        })

        result = validate_weather_data_schema(df)

        self.assertFalse(result['is_valid'])
        self.assertTrue(any('Invalid date format' in err for err in result['errors']))

    def test_validate_weather_data_schema_missing_columns(self):
        """Test schema validation with missing expected columns"""
        df = pd.DataFrame({
            'date': ['2020-01-01', '2020-01-02'],
            'temperature': [45.5, 48.2]
        })

        expected_cols = ['date', 'temperature', 'humidity', 'wind_speed']
        result = validate_weather_data_schema(df, expected_columns=expected_cols)

        self.assertFalse(result['is_valid'])
        self.assertTrue(any('Missing expected columns' in err for err in result['errors']))

    def test_validate_weather_data_schema_extreme_values(self):
        """Test schema validation with extreme temperature and humidity values"""
        df = pd.DataFrame({
            'date': ['2020-01-01', '2020-01-02'],
            'temperature': [45.5, 200.0],  # Extreme temp
            'humidity': [65, 150]  # Invalid humidity > 100
        })

        result = validate_weather_data_schema(df)

        self.assertTrue(any('Temperature values outside reasonable range' in warn
                          for warn in result['warnings']))
        self.assertTrue(any('Humidity values outside valid range' in warn
                          for warn in result['warnings']))

    def test_check_data_quality(self):
        """Test data quality check function"""
        df = pd.DataFrame({
            'col1': [1, 2, 3, np.nan, 5],
            'col2': ['a', 'b', 'a', 'b', 'c'],
            'col3': [1.1, 2.2, 3.3, 4.4, 5.5]
        })

        metrics = check_data_quality(df)

        self.assertEqual(metrics['row_count'], 5)
        self.assertEqual(metrics['column_count'], 3)
        self.assertIn('completeness', metrics)
        self.assertIn('uniqueness', metrics)
        self.assertEqual(metrics['completeness']['col1'], 80.0)  # 4/5 non-null
        self.assertEqual(metrics['completeness']['col2'], 100.0)

    def test_validate_and_clean_data(self):
        """Test data validation and cleaning"""
        df = pd.DataFrame({
            'date': ['2020-01-01', '2020-01-02', '2020-01-03', '2020-01-01'],
            'temperature': [45.5, 48.2, 52.3, 45.5],
            'humidity': [65, 70, 68, 65]
        })

        cleaned_df = validate_and_clean_data(df, drop_duplicates=True)

        self.assertEqual(len(cleaned_df), 3)  # One duplicate removed
        self.assertEqual(list(cleaned_df.columns), list(df.columns))

    def test_validate_and_clean_data_fill_missing(self):
        """Test data cleaning with missing value filling"""
        df = pd.DataFrame({
            'date': ['2020-01-01', '2020-01-02', '2020-01-03'],
            'temperature': [45.5, np.nan, 52.3],
            'humidity': [65, 70, np.nan]
        })

        fill_values = {'temperature': 50.0, 'humidity': 70}
        cleaned_df = validate_and_clean_data(df, fill_missing=fill_values)

        self.assertEqual(cleaned_df['temperature'].isna().sum(), 0)
        self.assertEqual(cleaned_df['humidity'].isna().sum(), 0)
        self.assertEqual(cleaned_df['temperature'].iloc[1], 50.0)


class TestScrapedDataAnalysis(unittest.TestCase):
    """Test suite for scrapped_data_analysis module"""

    def setUp(self):
        """Set up test fixtures"""
        self.sample_weather_df = pd.DataFrame({
            'year': [2020, 2020, 2020, 2021, 2021, 2021],
            'month': [1, 6, 12, 1, 6, 12],
            'date': pd.date_range('2020-01-01', periods=6, freq='6M'),
            'station': ['USW00023174', 'USW00023174', 'USW00023174',
                       'USW00094846', 'USW00094846', 'USW00094846'],
            'min_temp': [10.0, 20.0, 8.0, 5.0, 18.0, 3.0],
            'max_temp': [18.0, 32.0, 15.0, 12.0, 28.0, 10.0],
            'precipitation': [50.0, 10.0, 45.0, 60.0, 15.0, 55.0]
        })

    def test_process_seasonal_weather_data(self):
        """Test seasonal weather data processing"""
        result = process_seasonal_weather_data(self.sample_weather_df)

        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn('season', result.columns)
        self.assertIn('city', result.columns)
        self.assertIn('avg_temp', result.columns)
        self.assertTrue(len(result) > 0)

    def test_process_seasonal_weather_data_empty(self):
        """Test seasonal processing with empty DataFrame"""
        df = pd.DataFrame()

        with self.assertRaises(ValueError) as context:
            process_seasonal_weather_data(df)

        self.assertIn("cannot be None or empty", str(context.exception))

    def test_process_seasonal_weather_data_missing_columns(self):
        """Test seasonal processing with missing required columns"""
        df = pd.DataFrame({
            'year': [2020, 2021],
            'month': [1, 2]
            # Missing station, min_temp, max_temp
        })

        with self.assertRaises(ValueError) as context:
            process_seasonal_weather_data(df)

        self.assertIn("Missing required columns", str(context.exception))

    def test_seasons_mapping(self):
        """Test that seasons are correctly mapped"""
        self.assertEqual(seasons[1], 'Winter')
        self.assertEqual(seasons[6], 'Summer')
        self.assertEqual(seasons[9], 'Fall')
        self.assertEqual(seasons[4], 'Spring')

    def test_station_to_city_mapping(self):
        """Test station to city mapping"""
        self.assertEqual(station_to_city['USW00023174'], 'Los Angeles')
        self.assertEqual(station_to_city['USW00094846'], 'Chicago')
        self.assertIn('USW00012960', station_to_city)

    def test_plot_temperature_by_season(self):
        """Test temperature plotting by season"""
        seasonal_data = process_seasonal_weather_data(self.sample_weather_df)
        city = seasonal_data['city'].iloc[0]

        fig = plot_temperature_by_season(seasonal_data, city)

        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.axes), 1)

    def test_plot_temperature_by_season_invalid_city(self):
        """Test temperature plotting with invalid city"""
        seasonal_data = process_seasonal_weather_data(self.sample_weather_df)

        with self.assertRaises(ValueError) as context:
            plot_temperature_by_season(seasonal_data, 'InvalidCity')

        self.assertIn("not found in data", str(context.exception))

    def test_process_variability_weather_data(self):
        """Test weather variability processing"""
        result = process_variability_weather_data(self.sample_weather_df)

        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn('temperature_variability', result.columns)
        self.assertIn('temperature_anomaly', result.columns)

        # Check that variability is normalized between 0 and 1 (excluding NaN values)
        valid_variability = result['temperature_variability'].dropna()
        if len(valid_variability) > 0:
            self.assertTrue((valid_variability >= 0).all())
            self.assertTrue((valid_variability <= 1).all())

    def test_process_precipitation_data_by_month(self):
        """Test precipitation data processing by month"""
        result = process_precipitation_data_by_month(self.sample_weather_df)

        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn('precipitation_mean', result.columns)
        self.assertIn('city', result.columns)
        self.assertIn('month', result.columns)
        self.assertTrue(len(result) > 0)

    def test_process_precipitation_data_missing_columns(self):
        """Test precipitation processing with missing columns"""
        df = pd.DataFrame({
            'year': [2020, 2021],
            'month': [1, 2]
            # Missing precipitation column
        })

        with self.assertRaises(ValueError) as context:
            process_precipitation_data_by_month(df)

        self.assertIn("Missing required columns", str(context.exception))

    def test_process_total_precipitation_by_year(self):
        """Test total precipitation processing by year"""
        result = process_total_precipitation_by_year(self.sample_weather_df)

        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn('total_precipitation', result.columns)
        self.assertIn('city', result.columns)
        self.assertIn('year', result.columns)
        self.assertTrue(len(result) > 0)

    def test_process_total_precipitation_missing_columns(self):
        """Test total precipitation processing with missing columns"""
        df = pd.DataFrame({
            'year': [2020, 2021]
            # Missing precipitation column
        })

        with self.assertRaises(ValueError) as context:
            process_total_precipitation_by_year(df)

        self.assertIn("Missing required columns", str(context.exception))


class TestTemperatureTrendAnalysis(unittest.TestCase):
    """Test suite for temperature_trend_analysis module"""

    def setUp(self):
        """Set up test fixtures"""
        # Create seasonal data for trend analysis
        years = list(range(2010, 2021))
        seasons_list = ['Winter', 'Spring', 'Summer', 'Fall']
        cities = ['Los Angeles', 'Chicago']

        data = []
        for city in cities:
            for season in seasons_list:
                for year in years:
                    # Create trend: temperature increases over time
                    base_temp = 20 if season == 'Summer' else 10
                    temp = base_temp + (year - 2010) * 0.1 + np.random.normal(0, 0.5)
                    data.append({
                        'city': city,
                        'season': season,
                        'year': year,
                        'avg_temp': temp
                    })

        self.trend_df = pd.DataFrame(data)

    def test_analyze_temperature_trends(self):
        """Test temperature trend analysis"""
        results_df, figs = analyze_temperature_trends(self.trend_df)

        self.assertIsInstance(results_df, pd.DataFrame)
        self.assertIn('city', results_df.columns)
        self.assertIn('season', results_df.columns)
        self.assertIn('slope', results_df.columns)
        self.assertIn('r_squared', results_df.columns)
        self.assertTrue(len(results_df) > 0)
        self.assertTrue(len(figs) > 0)

    def test_analyze_temperature_trends_empty(self):
        """Test trend analysis with empty DataFrame"""
        df = pd.DataFrame()

        with self.assertRaises(ValueError) as context:
            analyze_temperature_trends(df)

        self.assertIn("cannot be None or empty", str(context.exception))

    def test_analyze_temperature_trends_missing_columns(self):
        """Test trend analysis with missing required columns"""
        df = pd.DataFrame({
            'city': ['Los Angeles', 'Chicago'],
            'year': [2020, 2021]
            # Missing season and avg_temp columns
        })

        with self.assertRaises(ValueError) as context:
            analyze_temperature_trends(df)

        self.assertIn("Missing required columns", str(context.exception))

    def test_analyze_temperature_trends_slope_sign(self):
        """Test that trend analysis correctly identifies positive slopes"""
        results_df, _ = analyze_temperature_trends(self.trend_df)

        # Most slopes should be positive (warming trend)
        positive_slopes = (results_df['slope'] > 0).sum()
        self.assertGreater(positive_slopes, 0)

    def test_analyze_temperature_trends_r_squared_range(self):
        """Test that R-squared values are in valid range [0, 1]"""
        results_df, _ = analyze_temperature_trends(self.trend_df)

        self.assertTrue((results_df['r_squared'] >= 0).all())
        self.assertTrue((results_df['r_squared'] <= 1).all())


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete workflow"""

    def test_full_workflow_with_mock_data(self):
        """Test the full analysis workflow with mock data"""
        # Create comprehensive mock data
        dates = pd.date_range('2018-01-01', '2020-12-31', freq='D')
        np.random.seed(42)

        df = pd.DataFrame({
            'date': dates,
            'year': dates.year,
            'month': dates.month,
            'station': np.random.choice(['USW00023174', 'USW00094846'], len(dates)),
            'min_temp': np.random.uniform(5, 15, len(dates)),
            'max_temp': np.random.uniform(20, 35, len(dates)),
            'precipitation': np.random.exponential(5, len(dates)),
            'humidity': np.random.uniform(40, 90, len(dates))
        })

        # Step 1: Validate data
        validation_result = validate_weather_data_schema(df)
        self.assertTrue(validation_result['is_valid'])

        # Step 2: Process seasonal data
        seasonal_data = process_seasonal_weather_data(df)
        self.assertGreater(len(seasonal_data), 0)

        # Step 3: Analyze temperature trends
        trend_results, trend_figs = analyze_temperature_trends(seasonal_data)
        self.assertGreater(len(trend_results), 0)

        # Step 4: Process precipitation
        precip_data = process_precipitation_data_by_month(df)
        self.assertGreater(len(precip_data), 0)

        total_precip = process_total_precipitation_by_year(df)
        self.assertGreater(len(total_precip), 0)


def run_tests():
    """Run all tests and generate report"""
    # Suppress matplotlib warnings during tests
    warnings.filterwarnings('ignore', category=UserWarning, module='matplotlib')

    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add all test classes
    suite.addTests(loader.loadTestsFromTestCase(TestDataFunctions))
    suite.addTests(loader.loadTestsFromTestCase(TestScrapedDataAnalysis))
    suite.addTests(loader.loadTestsFromTestCase(TestTemperatureTrendAnalysis))
    suite.addTests(loader.loadTestsFromTestCase(TestIntegration))

    # Run tests with verbose output
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Print summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"Tests Run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    print("="*70)

    return result


if __name__ == '__main__':
    run_tests()
