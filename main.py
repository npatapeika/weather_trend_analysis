import sys
import json
import pandas as pd
import matplotlib.pyplot as plt
import os
from pyathena import connect
from dotenv import load_dotenv
from data_functions import *
from scrapped_data_analysis import *
from temperature_trend_analysis import *

load_dotenv()

config_file = sys.argv[1] if len(sys.argv) > 1 else "athena_config.json"
ddl_output_file = sys.argv[2] if len(sys.argv) > 2 else "ddl_output.sql"

# Load config with environment variable fallback
config = {}
if os.path.exists(config_file):
    with open(config_file) as file:
        config = json.load(file)

underground_weather_table = os.getenv('UNDERGROUND_WEATHER_TABLE') or config.get("underground_weather_data", "underground_weather.underground_weather")

def prepare_dataframe(df):
    df['date'] = pd.to_datetime(df['date'])
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    return df

# Main execution
try:
    conn = get_athena_connection(config)
    df = get_underground_weather_data(conn, underground_weather_table, start_year=1970, end_year=2021)
    if df is not None:
        print("Original DataFrame columns:")
        print(df.columns)
        df = prepare_dataframe(df)
                         
         # Plot seasonal data
        seasonal_data, variability_data, figs = analyze_and_plot_weather_data(df)
        
        # Perform temperature trend analysis
        results, trend_figs = analyze_temperature_trends(seasonal_data)
        
        # Print results
        print("\nTemperature Trend Analysis Results:")
        print(results)
        
        # Plot precipitation data
        monthly_avg_precipitation = process_precipitation_data_by_month(df)
        
        print("\nMonthly Average Precipitation Data:")
        print(monthly_avg_precipitation.head())
        
        precipitation_fig = plot_precipitation(monthly_avg_precipitation)
        
        total_precipitation_data = process_total_precipitation_by_year(df)
        total_precipitation_fig = plot_total_precipitation_by_year(total_precipitation_data)
        
    for seasonal_fig, variability_fig in figs:
        plt.figure(seasonal_fig.number)
        plt.draw()
        plt.pause(0.1)
        plt.figure(variability_fig.number)
        plt.draw()
        plt.pause(0.1)
    
    for fig in trend_figs:
        plt.figure(fig.number)
        plt.draw()
        plt.pause(0.1)
    
    plt.figure(precipitation_fig.number)
    plt.draw()
    plt.pause(0.1)
    
    plt.figure(total_precipitation_fig.number)
    plt.draw()
    plt.pause(0.1)
    
    plt.show(block=True)  

               
except Exception as e:
    print(f"An error occurred: {e}")
    import traceback
    traceback.print_exc()

finally:
    if 'conn' in locals():
        conn.close()