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

def get_underground_weather_data(conn, table_name, start_year=None, end_year=None, station=None):
    weather_query = f"SELECT * FROM {table_name}"
    
    conditions = []
    
    if start_year is not None:
        conditions.append(f"YEAR(cast(date as date)) >= {start_year}")
    
    if end_year is not None:
        conditions.append(f"YEAR(cast(date as date)) <= {end_year}")
    
    if station is not None:
        conditions.append(f"station = '{station}'")
    
    if conditions:
        weather_query += " WHERE " + " AND ".join(conditions)
    
    try:
        weather_df = pd.read_sql_query(weather_query, conn)
        return weather_df
    except Exception as e:
        print(f"Error executing query: {e}")
        return None
