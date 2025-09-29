import sys
import json
import pandas as pd
import matplotlib.pyplot as plt
import os
import argparse
import logging
from datetime import datetime
from pyathena import connect
from dotenv import load_dotenv
from data_functions import *
from scrapped_data_analysis import *
from temperature_trend_analysis import *

load_dotenv()

def setup_logging(verbose=False, output_dir='.'):
    """
    Configure logging with file and console handlers.
    Creates timestamped log file in output directory.
    """
    log_level = logging.DEBUG if verbose else logging.INFO
    log_filename = os.path.join(output_dir, f"weather_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Setup file handler
    file_handler = logging.FileHandler(log_filename)
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)

    # Setup console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING if not verbose else logging.INFO)
    console_handler.setFormatter(formatter)

    # Setup root logger
    logger = logging.getLogger()
    logger.setLevel(log_level)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger, log_filename

def parse_arguments():
    """
    Parse command-line arguments for weather data analysis.
    Supports date ranges, station filtering, and output options.
    """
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

def validate_arguments(args):
    """
    Validate command-line arguments and create output directory if needed.
    Checks year ranges and directory permissions.
    """
    logger = logging.getLogger(__name__)

    # Validate year range
    if args.start_year < 1900 or args.start_year > 2100:
        raise ValueError(f"Invalid start_year: {args.start_year}. Must be between 1900 and 2100")

    if args.end_year < 1900 or args.end_year > 2100:
        raise ValueError(f"Invalid end_year: {args.end_year}. Must be between 1900 and 2100")

    if args.start_year > args.end_year:
        raise ValueError(f"start_year ({args.start_year}) cannot be greater than end_year ({args.end_year})")

    # Validate output directory
    if not os.path.exists(args.output_dir):
        try:
            os.makedirs(args.output_dir, exist_ok=True)
            logger.info(f"Created output directory: {args.output_dir}")
        except OSError as e:
            raise ValueError(f"Cannot create output directory '{args.output_dir}': {e}")

    if not os.access(args.output_dir, os.W_OK):
        raise ValueError(f"Output directory '{args.output_dir}' is not writable")

    logger.debug(f"Arguments validated successfully")

def load_configuration(config_file, logger):
    """
    Load configuration from JSON file with error handling.
    Falls back to environment variables if file not found.
    """
    config = {}

    try:
        if os.path.exists(config_file):
            logger.info(f"Loading configuration from: {config_file}")
            with open(config_file, 'r') as file:
                config = json.load(file)
            logger.debug(f"Configuration loaded successfully with {len(config)} parameters")
        else:
            if config_file != 'athena_config.json':  # Only warn if user specified custom config
                logger.warning(f"Configuration file {config_file} not found. Using environment variables only.")
            else:
                logger.info("Using default configuration with environment variables")
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in configuration file {config_file}: {e}")
        raise ValueError(f"Configuration file contains invalid JSON: {e}")
    except IOError as e:
        logger.error(f"Error reading configuration file {config_file}: {e}")
        raise ValueError(f"Cannot read configuration file: {e}")

    return config

def prepare_dataframe(df, logger):
    """
    Prepare DataFrame for analysis by converting dates and extracting year/month.
    Validates required columns and handles invalid dates.
    """
    try:
        logger.info("Preparing dataframe for analysis")

        # Validate required columns
        required_columns = ['date']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")

        # Convert date column
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        invalid_dates = df['date'].isna().sum()
        if invalid_dates > 0:
            logger.warning(f"Found {invalid_dates} invalid dates, dropping these rows")
            df = df.dropna(subset=['date'])

        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month

        logger.info(f"DataFrame prepared successfully: {len(df)} records from {df['year'].min()} to {df['year'].max()}")
        return df
    except Exception as e:
        logger.error(f"Error preparing dataframe: {e}")
        raise

def main():
    """
    Main execution function that orchestrates the complete weather data analysis workflow.
    Handles database connection, data retrieval, analysis, and visualization.
    """
    logger = None
    conn = None

    try:
        # Parse arguments
        args = parse_arguments()

        # Setup logging
        logger, log_filename = setup_logging(args.verbose, args.output_dir)
        logger.info("=== Weather Data Analysis Started ===")
        logger.info(f"Command line arguments: {vars(args)}")
        logger.info(f"Log file: {log_filename}")

        # Validate arguments
        validate_arguments(args)

        # Load configuration
        config = load_configuration(args.config, logger)

        # Get table name
        underground_weather_table = (args.table or
                                    os.getenv('UNDERGROUND_WEATHER_TABLE') or
                                    config.get("underground_weather_data", "underground_weather.underground_weather"))

        logger.info(f"Using table: {underground_weather_table}")
        logger.info(f"Analysis period: {args.start_year} - {args.end_year}")

        if args.station:
            logger.info(f"Analyzing specific station: {args.station}")
        else:
            logger.info("Analyzing all available stations")

        # Establish database connection
        try:
            logger.info("Establishing database connection...")
            conn = get_athena_connection(config)
            logger.info("Database connection established successfully")
        except Exception as e:
            logger.error(f"Failed to establish database connection: {e}")
            raise ConnectionError(f"Database connection failed: {e}")

        # Retrieve data
        try:
            logger.info("Retrieving weather data from database...")
            df = get_underground_weather_data(conn, underground_weather_table,
                                            start_year=args.start_year,
                                            end_year=args.end_year,
                                            station=args.station)

            if df is None or df.empty:
                error_msg = "No data retrieved from database. Check your configuration and table name."
                logger.error(error_msg)
                print(error_msg)
                return 1

            logger.info(f"Retrieved {len(df)} records successfully")
            logger.debug(f"DataFrame columns: {list(df.columns)}")
            print("Original DataFrame columns:")
            print(df.columns)
            print(f"Retrieved {len(df)} records")

        except Exception as e:
            logger.error(f"Failed to retrieve data: {e}")
            raise

        # Prepare dataframe
        try:
            df = prepare_dataframe(df, logger)
        except Exception as e:
            logger.error(f"Failed to prepare dataframe: {e}")
            raise

        # Perform analysis
        try:
            logger.info("Starting seasonal weather data analysis...")
            seasonal_data, variability_data, figs = analyze_and_plot_weather_data(df)
            logger.info(f"Seasonal analysis completed: {len(seasonal_data)} seasonal records")

            logger.info("Starting temperature trend analysis...")
            results, trend_figs = analyze_temperature_trends(seasonal_data)
            logger.info(f"Temperature trend analysis completed: {len(results)} trend results")

            print("\nTemperature Trend Analysis Results:")
            print(results)

            logger.info("Processing precipitation data...")
            monthly_avg_precipitation = process_precipitation_data_by_month(df)
            logger.info(f"Monthly precipitation processing completed: {len(monthly_avg_precipitation)} records")

            print("\nMonthly Average Precipitation Data:")
            print(monthly_avg_precipitation.head())

            precipitation_fig = plot_precipitation(monthly_avg_precipitation)
            total_precipitation_data = process_total_precipitation_by_year(df)
            total_precipitation_fig = plot_total_precipitation_by_year(total_precipitation_data)

            logger.info("All analysis completed successfully")

        except Exception as e:
            logger.error(f"Analysis failed: {e}")
            raise

        # Handle plotting
        try:
            if not args.no_plots:
                logger.info("Displaying interactive plots...")

                for i, (seasonal_fig, variability_fig) in enumerate(figs):
                    logger.debug(f"Displaying seasonal and variability plots {i+1}")
                    plt.figure(seasonal_fig.number)
                    plt.draw()
                    plt.pause(0.1)
                    plt.figure(variability_fig.number)
                    plt.draw()
                    plt.pause(0.1)

                for i, fig in enumerate(trend_figs):
                    logger.debug(f"Displaying trend plot {i+1}")
                    plt.figure(fig.number)
                    plt.draw()
                    plt.pause(0.1)

                logger.debug("Displaying precipitation plots")
                plt.figure(precipitation_fig.number)
                plt.draw()
                plt.pause(0.1)

                plt.figure(total_precipitation_fig.number)
                plt.draw()
                plt.pause(0.1)

                logger.info("All plots displayed, waiting for user interaction...")
                plt.show(block=True)
            else:
                logger.info("Skipping interactive plots (--no-plots flag used)")
                plt.close('all')

        except Exception as e:
            logger.error(f"Error displaying plots: {e}")
            raise

        logger.info("=== Weather Data Analysis Completed Successfully ===")
        return 0

    except KeyboardInterrupt:
        if logger:
            logger.info("Analysis interrupted by user")
        print("\nAnalysis interrupted by user")
        return 1

    except Exception as e:
        if logger:
            logger.error(f"Unexpected error occurred: {e}")
            logger.debug("Exception details:", exc_info=True)
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()
        return 1

    finally:
        try:
            if conn:
                conn.close()
                if logger:
                    logger.info("Database connection closed")
        except Exception as e:
            if logger:
                logger.error(f"Error closing database connection: {e}")

if __name__ == "__main__":
    sys.exit(main())