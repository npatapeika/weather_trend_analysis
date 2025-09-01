import pandas as pd
from pyathena import connect
import matplotlib
matplotlib.use('TkAgg', force=True)

def get_athena_connection(config):
    s3_bucket = config["s3_bucket"]
    s3_aws_key_id = config["s3_aws_key_id"]
    s3_aws_secret_key = config["s3_aws_secret_key"]
    aws_region = config["aws_region"]
    athena_results_bucket = config["athena_results_bucket"]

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
