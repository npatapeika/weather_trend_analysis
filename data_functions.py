import pandas as pd
from pyathena import connect
import matplotlib
import os
from dotenv import load_dotenv

matplotlib.use('TkAgg', force=True)
load_dotenv()

def get_athena_connection(config=None):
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
    if not table_name:
        raise ValueError("Table name cannot be empty")
    
    if start_year is not None and (not isinstance(start_year, int) or start_year < 1900 or start_year > 2100):
        raise ValueError(f"Invalid start_year: {start_year}. Must be an integer between 1900 and 2100")
    
    if end_year is not None and (not isinstance(end_year, int) or end_year < 1900 or end_year > 2100):
        raise ValueError(f"Invalid end_year: {end_year}. Must be an integer between 1900 and 2100")
    
    if start_year and end_year and start_year > end_year:
        raise ValueError(f"start_year ({start_year}) cannot be greater than end_year ({end_year})")
    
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
    """Optimize DataFrame memory usage by converting data types"""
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
        print(f"Memory optimization: {reduction:.1f}% reduction ({original_memory/1024**2:.1f}MB → {optimized_memory/1024**2:.1f}MB)")
    
    return df
