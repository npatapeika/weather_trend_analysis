import sys
import json
import pandas as pd
import matplotlib.pyplot as plt
import os
import argparse
from pyathena import connect
from dotenv import load_dotenv
from data_functions import *
from scrapped_data_analysis import *
from temperature_trend_analysis import *

load_dotenv()

def parse_arguments():
    parser = argparse.ArgumentParser(
        description='Underground Weather Data Analysis Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python main.py                                    # Run with defaults
  python main.py --start-year 1980 --end-year 2020 # Analyze specific date range
  python main.py --station USW00023174             # Analyze specific station
  python main.py --config my_config.json           # Use custom config file
  python main.py --no-plots                        # Skip interactive plotting
        ''')
    
    parser.add_argument('--config', '-c', 
                       default='athena_config.json',
                       help='Path to configuration file (default: athena_config.json)')
    
    parser.add_argument('--start-year', '-s', 
                       type=int, default=1970,
                       help='Start year for analysis (default: 1970)')
    
    parser.add_argument('--end-year', '-e', 
                       type=int, default=2021,
                       help='End year for analysis (default: 2021)')
    
    parser.add_argument('--station',
                       help='Specific station ID to analyze (default: all stations)')
    
    parser.add_argument('--table', '-t',
                       help='Override database table name')
    
    parser.add_argument('--no-plots', action='store_true',
                       help='Skip interactive plotting (useful for batch processing)')
    
    parser.add_argument('--output-dir', '-o',
                       default='.',
                       help='Output directory for generated files (default: current directory)')
    
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose output')
    
    return parser.parse_args()

args = parse_arguments()

config_file = args.config
if args.verbose:
    print(f"Using configuration file: {config_file}")

# Load config with environment variable fallback
config = {}
if os.path.exists(config_file):
    with open(config_file) as file:
        config = json.load(file)
elif not args.config == 'athena_config.json':  # Only warn if user specified custom config
    print(f"Warning: Configuration file {config_file} not found. Using environment variables only.")

underground_weather_table = args.table or os.getenv('UNDERGROUND_WEATHER_TABLE') or config.get("underground_weather_data", "underground_weather.underground_weather")

if args.verbose:
    print(f"Using table: {underground_weather_table}")
    print(f"Date range: {args.start_year} - {args.end_year}")
    if args.station:
        print(f"Analyzing station: {args.station}")
    else:
        print("Analyzing all stations")

def prepare_dataframe(df):
    df['date'] = pd.to_datetime(df['date'])
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    return df

# Main execution
try:
    conn = get_athena_connection(config)
    if args.verbose:
        print("Database connection established successfully")
    
    df = get_underground_weather_data(conn, underground_weather_table, 
                                    start_year=args.start_year, 
                                    end_year=args.end_year,
                                    station=args.station)
    
    if df is None or df.empty:
        print("No data retrieved from database. Check your configuration and table name.")
        exit(1)
        
    print("Original DataFrame columns:")
    print(df.columns)
    print(f"Retrieved {len(df)} records")
    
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
        
    if not args.no_plots:
        if args.verbose:
            print("Displaying interactive plots...")
        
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
    else:
        if args.verbose:
            print("Skipping interactive plots (--no-plots flag used)")
        
        # Close all figures to free memory
        plt.close('all')  

               
except Exception as e:
    print(f"An error occurred: {e}")
    import traceback
    traceback.print_exc()

finally:
    if 'conn' in locals():
        conn.close()