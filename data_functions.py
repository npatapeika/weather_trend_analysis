import pandas as pd
from pyathena import connect
import matplotlib
import os
from dotenv import load_dotenv
from typing import Dict, List, Optional, Any
import logging

matplotlib.use('TkAgg', force=True)
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def get_athena_connection(config=None):
    """
    Establish connection to AWS Athena database.
    Uses environment variables with fallback to config file for credentials.
    """
    # Use environment variables with fallback to config file
    s3_aws_key_id = os.getenv('AWS_ACCESS_KEY_ID') or (config and config.get("s3_aws_key_id"))
    s3_aws_secret_key = os.getenv('AWS_SECRET_ACCESS_KEY') or (config and config.get("s3_aws_secret_key"))
    aws_region = os.getenv('AWS_REGION') or (config and config.get("aws_region"))
    athena_results_bucket = os.getenv('ATHENA_RESULTS_BUCKET') or (config and config.get("athena_results_bucket"))

    if not all([s3_aws_key_id, s3_aws_secret_key, aws_region, athena_results_bucket]):
        raise ValueError("Missing required AWS configuration. Check environment variables or config file.")

    # Connect to Athena
    conn = connect(s3_staging_dir=athena_results_bucket,
                   region_name=aws_region,
                   aws_access_key_id=s3_aws_key_id,
                   aws_secret_access_key=s3_aws_secret_key)
    return conn

def get_underground_weather_data(conn, table_name, start_year=None, end_year=None, station=None, chunk_size=None):
    """
    Query weather data from Athena database with optional filters.
    Validates inputs, builds SQL query, and returns optimized DataFrame.
    """
    # Validate table name
    if not table_name:
        raise ValueError("Table name cannot be empty")

    # Validate year parameters
    if start_year is not None and (not isinstance(start_year, int) or start_year < 1900 or start_year > 2100):
        raise ValueError(f"Invalid start_year: {start_year}. Must be an integer between 1900 and 2100")

    if end_year is not None and (not isinstance(end_year, int) or end_year < 1900 or end_year > 2100):
        raise ValueError(f"Invalid end_year: {end_year}. Must be an integer between 1900 and 2100")

    if start_year and end_year and start_year > end_year:
        raise ValueError(f"start_year ({start_year}) cannot be greater than end_year ({end_year})")

    # Build SQL query with WHERE conditions
    weather_query = f"SELECT * FROM {table_name}"
    conditions = []

    if start_year is not None:
        conditions.append(f"YEAR(cast(date as date)) >= {start_year}")

    if end_year is not None:
        conditions.append(f"YEAR(cast(date as date)) <= {end_year}")

    if station is not None:
        # Sanitize station input to prevent SQL injection
        station = str(station).replace("'", "''")
        conditions.append(f"station = '{station}'")

    if conditions:
        weather_query += " WHERE " + " AND ".join(conditions)

    # Execute query and handle errors
    try:
        if chunk_size:
            # Process data in chunks for large datasets
            chunk_iter = pd.read_sql_query(weather_query, conn, chunksize=chunk_size)
            weather_df = pd.concat(chunk_iter, ignore_index=True)
        else:
            weather_df = pd.read_sql_query(weather_query, conn)

        if weather_df is None or weather_df.empty:
            print(f"Warning: No data found for query: {weather_query}")
            return pd.DataFrame()

        # Optimize memory usage
        weather_df = optimize_dataframe_memory(weather_df)

        return weather_df
    except pd.DatabaseError as e:
        print(f"Database error executing query: {e}")
        raise
    except pd.ParserError as e:
        print(f"Error parsing query results: {e}")
        raise
    except Exception as e:
        print(f"Unexpected error executing query: {e}")
        raise

def optimize_dataframe_memory(df):
    """
    Reduce DataFrame memory usage by downcasting numeric types and converting to categories.
    Reports memory savings if reduction exceeds 5%.
    """
    original_memory = df.memory_usage(deep=True).sum()

    # Convert object columns to category if they have few unique values
    for col in df.select_dtypes(include=['object']).columns:
        num_unique = df[col].nunique()
        num_total = len(df[col])
        if num_unique / num_total < 0.5:  # Less than 50% unique values
            df[col] = df[col].astype('category')
    
    # Convert float64 to float32 where possible
    for col in df.select_dtypes(include=['float64']).columns:
        if df[col].max() < 1e6 and df[col].min() > -1e6:  # Safe range for float32
            df[col] = df[col].astype('float32')
    
    # Convert int64 to smaller int types where possible
    for col in df.select_dtypes(include=['int64']).columns:
        col_min = df[col].min()
        col_max = df[col].max()
        
        if col_min >= -128 and col_max <= 127:
            df[col] = df[col].astype('int8')
        elif col_min >= -32768 and col_max <= 32767:
            df[col] = df[col].astype('int16')
        elif col_min >= -2147483648 and col_max <= 2147483647:
            df[col] = df[col].astype('int32')
    
    optimized_memory = df.memory_usage(deep=True).sum()
    reduction = (original_memory - optimized_memory) / original_memory * 100
    
    if reduction > 5:  # Only print if significant reduction
        print(f"Memory optimization: {reduction:.1f}% reduction ({original_memory/1024**2:.1f}MB -> {optimized_memory/1024**2:.1f}MB)")
    
    return df

def validate_weather_data_schema(df: pd.DataFrame, expected_columns: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Validate weather data schema and data quality.

    Args:
        df: DataFrame to validate
        expected_columns: Optional list of expected column names

    Returns:
        Dictionary with validation results
    """
    validation_results = {
        'is_valid': True,
        'errors': [],
        'warnings': [],
        'schema_info': {}
    }

    # Check if DataFrame is empty
    if df.empty:
        validation_results['errors'].append("DataFrame is empty")
        validation_results['is_valid'] = False
        return validation_results

    # Check expected columns if provided
    if expected_columns:
        missing_columns = set(expected_columns) - set(df.columns)
        if missing_columns:
            validation_results['errors'].append(f"Missing expected columns: {missing_columns}")
            validation_results['is_valid'] = False

        extra_columns = set(df.columns) - set(expected_columns)
        if extra_columns:
            validation_results['warnings'].append(f"Extra columns found: {extra_columns}")

    # Common weather data columns to check
    weather_columns = {
        'date': ['date', 'datetime', 'timestamp'],
        'temperature': ['temp', 'temperature', 'temperaturef', 'temperaturec'],
        'humidity': ['humidity', 'relative_humidity', 'rh'],
        'precipitation': ['precip', 'precipitation', 'rain', 'rainfall'],
        'station': ['station', 'station_id', 'station_name']
    }

    # Check for common weather columns
    found_columns = {}
    for category, possible_names in weather_columns.items():
        matches = [col for col in df.columns if col.lower() in [name.lower() for name in possible_names]]
        if matches:
            found_columns[category] = matches[0]

    validation_results['schema_info']['found_columns'] = found_columns

    # Validate date column if found
    if 'date' in found_columns:
        date_col = found_columns['date']
        try:
            # Try to convert to datetime
            pd.to_datetime(df[date_col])
            validation_results['schema_info']['date_column'] = date_col
        except Exception as e:
            validation_results['errors'].append(f"Invalid date format in column '{date_col}': {str(e)}")
            validation_results['is_valid'] = False

    # Validate numeric columns
    numeric_categories = ['temperature', 'humidity', 'precipitation']
    for category in numeric_categories:
        if category in found_columns:
            col = found_columns[category]
            if not pd.api.types.is_numeric_dtype(df[col]):
                validation_results['warnings'].append(f"Column '{col}' should be numeric but is {df[col].dtype}")

    # Check for null values
    null_counts = df.isnull().sum()
    columns_with_nulls = null_counts[null_counts > 0]
    if not columns_with_nulls.empty:
        validation_results['warnings'].append(f"Null values found: {columns_with_nulls.to_dict()}")

    # Check for duplicate rows
    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        validation_results['warnings'].append(f"Found {duplicate_count} duplicate rows")

    # Data range validation
    if 'temperature' in found_columns:
        temp_col = found_columns['temperature']
        temp_min = df[temp_col].min()
        temp_max = df[temp_col].max()

        # Reasonable temperature range check (-100°F to 150°F or -73°C to 65°C)
        if temp_min < -100 or temp_max > 150:
            validation_results['warnings'].append(
                f"Temperature values outside reasonable range: min={temp_min}, max={temp_max}"
            )

    if 'humidity' in found_columns:
        hum_col = found_columns['humidity']
        hum_min = df[hum_col].min()
        hum_max = df[hum_col].max()

        # Humidity should be 0-100%
        if hum_min < 0 or hum_max > 100:
            validation_results['warnings'].append(
                f"Humidity values outside valid range (0-100): min={hum_min}, max={hum_max}"
            )

    # Log validation results
    if validation_results['is_valid']:
        logger.info("Data validation passed")
        if validation_results['warnings']:
            for warning in validation_results['warnings']:
                logger.warning(warning)
    else:
        logger.error("Data validation failed")
        for error in validation_results['errors']:
            logger.error(error)

    return validation_results

def check_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Perform comprehensive data quality checks.

    Args:
        df: DataFrame to check

    Returns:
        Dictionary with quality metrics
    """
    quality_metrics = {
        'row_count': len(df),
        'column_count': len(df.columns),
        'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2,
        'completeness': {},
        'uniqueness': {},
        'data_types': {}
    }

    # Completeness: percentage of non-null values per column
    for col in df.columns:
        non_null_pct = (df[col].notna().sum() / len(df)) * 100
        quality_metrics['completeness'][col] = round(non_null_pct, 2)

    # Uniqueness: percentage of unique values per column
    for col in df.columns:
        unique_pct = (df[col].nunique() / len(df)) * 100
        quality_metrics['uniqueness'][col] = round(unique_pct, 2)

    # Data types
    quality_metrics['data_types'] = {col: str(dtype) for col, dtype in df.dtypes.items()}

    logger.info(f"Data quality check: {quality_metrics['row_count']} rows, {quality_metrics['column_count']} columns")

    return quality_metrics

def validate_and_clean_data(df: pd.DataFrame,
                           drop_duplicates: bool = False,
                           fill_missing: Optional[Dict[str, Any]] = None,
                           expected_columns: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Validate and clean weather data.

    Args:
        df: DataFrame to validate and clean
        drop_duplicates: Whether to remove duplicate rows
        fill_missing: Dictionary mapping column names to fill values for missing data
        expected_columns: Optional list of expected column names

    Returns:
        Cleaned DataFrame
    """
    logger.info("Starting data validation and cleaning")

    # Validate schema
    validation_results = validate_weather_data_schema(df, expected_columns)

    if not validation_results['is_valid']:
        raise ValueError(f"Data validation failed: {validation_results['errors']}")

    # Create a copy to avoid modifying original
    cleaned_df = df.copy()

    # Drop duplicates if requested
    if drop_duplicates:
        original_count = len(cleaned_df)
        cleaned_df = cleaned_df.drop_duplicates()
        removed_count = original_count - len(cleaned_df)
        if removed_count > 0:
            logger.info(f"Removed {removed_count} duplicate rows")

    # Fill missing values if specified
    if fill_missing:
        for col, fill_value in fill_missing.items():
            if col in cleaned_df.columns:
                null_count = cleaned_df[col].isnull().sum()
                if null_count > 0:
                    cleaned_df[col] = cleaned_df[col].fillna(fill_value)
                    logger.info(f"Filled {null_count} missing values in column '{col}' with {fill_value}")

    # Check data quality
    quality_metrics = check_data_quality(cleaned_df)

    logger.info("Data validation and cleaning completed")

    return cleaned_df
