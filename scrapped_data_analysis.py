import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import logging
from scipy.stats import linregress

seasons = {1: 'Winter', 2: 'Winter', 3: 'Spring', 4: 'Spring', 5: 'Spring',
               6: 'Summer', 7: 'Summer', 8: 'Summer', 9: 'Fall', 10: 'Fall',
               11: 'Fall', 12: 'Winter'}

station_to_city = {
    'USW00023174': 'Los Angeles',
    'USW00094846': 'Chicago',
    'USW00012960': 'Houston',
    'USW00023183': 'Phoenix',
    'USC00186350': 'New York City'
}


def process_seasonal_weather_data(df, year_column='year', month_column='month'):
    """
    Aggregate weather data by season, year, and city.
    Maps stations to cities and calculates min/max/average temperatures per season.
    """
    if df is None or df.empty:
        raise ValueError("DataFrame cannot be None or empty")

    required_columns = [year_column, month_column, 'station', 'min_temp', 'max_temp']
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    
    df['season'] = df[month_column].map(seasons)
    df['city'] = df['station'].map(station_to_city)
    
    # Check for unmapped stations
    unmapped_stations = df[df['city'].isna()]['station'].unique()
    if len(unmapped_stations) > 0:
        print(f"Warning: Unmapped stations found: {unmapped_stations}")
        df = df.dropna(subset=['city'])
    
    grouped = df.groupby([year_column, 'season', 'city'])
    
    result = grouped.agg({
        'min_temp': ['min', 'mean'],
        'max_temp': ['mean', 'max']
    }).reset_index()
    
    result.columns = ['year', 'season', 'city', 'min_temp', 'min_temp_mean', 'max_temp_mean', 'max_temp']
    
    result['avg_temp'] = (result['min_temp_mean'] + result['max_temp_mean']) / 2
    
    return result

def plot_temperature_by_season(data, city):
    """
    Create line plot showing seasonal temperature trends for a specific city.
    Displays min, average, and max temperatures by year for each season.
    """
    if data is None or data.empty:
        raise ValueError("Data cannot be None or empty")
    
    if city not in data['city'].unique():
        raise ValueError(f"City '{city}' not found in data. Available cities: {data['city'].unique().tolist()}")
    
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = {'Winter': 'blue', 'Spring': 'green', 'Summer': 'red', 'Fall': 'orange'}

    for season in ['Winter', 'Spring', 'Summer', 'Fall']:
        season_data = data[(data['city'] == city) & (data['season'] == season)]
        
        if not season_data.empty:
            color = colors[season]
            ax.plot(season_data['year'], season_data['min_temp'], linestyle=':', color=color, alpha=0.7)
            ax.plot(season_data['year'], season_data['avg_temp'], label=f'{season}', color=color)
            ax.plot(season_data['year'], season_data['max_temp'], linestyle=':', color=color, alpha=0.7)
    
    ax.set_title(f'Seasonal Weather Data - {city}', fontsize=16, fontweight='bold')
    ax.set_xlabel('Year')
    ax.set_ylabel('Temperature (°C)')
    ax.legend(loc='best')
    
    plt.tight_layout()
    
    # Add explicit memory management
    fig.canvas.draw()
    return fig

def process_variability_weather_data(df, year_column='year', date_column='date'):
    """
    Calculate temperature variability and anomalies by season, year, and city.
    Computes standard deviations and normalizes variability to 0-1 range.
    """
    df[date_column] = pd.to_datetime(df[date_column])
    df['city'] = df['station'].map(station_to_city)
    
    if year_column not in df.columns:
        df[year_column] = df[date_column].dt.year
    if 'month' not in df.columns:
        df['month'] = df[date_column].dt.month
    
    df['season'] = df['month'].map(seasons)

    if 'avg_temp' not in df.columns:
        df['avg_temp'] = (df['min_temp'] + df['max_temp']) / 2
    
    grouped = df.groupby([year_column, 'season', 'city'])
    
    result = grouped.agg({
        'min_temp': ['min', 'mean', 'std'],
        'max_temp': ['mean', 'max', 'std'],
        'avg_temp': ['mean', 'std']
    }).reset_index()
    
    result.columns = ['year', 'season', 'city',
                      'min_temp', 'min_temp_mean', 'min_temp_std', 
                      'max_temp_mean', 'max_temp', 'max_temp_std', 
                      'avg_temp_mean', 'avg_temp_std']
    
    result['temperature_variability'] = np.sqrt(
        (result['min_temp_std']**2 + result['max_temp_std']**2 + result['avg_temp_std']**2)/3)
    
    result['temperature_anomaly'] = (result['avg_temp_mean'] - result['avg_temp_mean'].mean()) / result['avg_temp_mean'].std()
    
    # Normalize temperature variability to [0, 1] range
    min_variability = result['temperature_variability'].min()
    max_variability = result['temperature_variability'].max()

    # Handle case where all values are the same (division by zero)
    if max_variability - min_variability > 0:
        result['temperature_variability'] = (result['temperature_variability'] - min_variability) / (max_variability - min_variability)
    else:
        result['temperature_variability'] = 0.0
    
    return result

def plot_temperature_variability(data, city):
    """
    Plot normalized temperature variability over time by season for a specific city.
    Shows how temperature stability changes across years.
    """
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = {'Winter': 'blue', 'Spring': 'green', 'Summer': 'red', 'Fall': 'orange'}

    for season in ['Winter', 'Spring', 'Summer', 'Fall']:
        season_data = data[(data['city'] == city) & (data['season'] == season)]
        
        if not season_data.empty:
            color = colors[season]
            ax.plot(season_data['year'], season_data['temperature_variability'], 
                    label=f'{season}', color=color, 
                    marker='o', linestyle='-', markersize=4)

    ax.set_title(f'Temperature Variability - {city}', fontsize=16, fontweight='bold')
    ax.set_xlabel('Year')
    ax.set_ylabel('Temperature Variability (normalized)')
    ax.legend(loc='best')

    ax.set_ylim(0, 1)
    ax.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    fig.canvas.draw()
    return fig


def analyze_and_plot_weather_data(df):
    """
    Main analysis function that processes and plots seasonal weather data.
    Creates temperature and variability plots for all mapped cities.
    """
    logger = logging.getLogger(__name__)

    try:
        logger.debug("Starting seasonal data processing")
        seasonal_data = process_seasonal_weather_data(df)

        logger.debug("Starting variability data processing")
        variability_data = process_variability_weather_data(df)

        # Get unique cities, filtering out None values
        cities = df['station'].map(station_to_city).dropna().unique()

        if len(cities) == 0:
            logger.warning("No valid cities found in station mapping")
            raise ValueError("No valid cities found in station mapping")

        logger.debug(f"Processing plots for {len(cities)} cities: {list(cities)}")

        figs = []
        for city in cities:
            try:
                logger.debug(f"Creating plots for {city}")
                seasonal_fig = plot_temperature_by_season(seasonal_data, city)
                variability_fig = plot_temperature_variability(variability_data, city)
                figs.append((seasonal_fig, variability_fig))
                logger.debug(f"Successfully created plots for {city}")
            except Exception as e:
                logger.error(f"Failed to create plots for {city}: {e}")
                # Continue with other cities instead of failing completely
                continue

        if len(figs) == 0:
            logger.error("Failed to create any plots")
            raise ValueError("Failed to create any plots for the available data")

        logger.info(f"Successfully created plots for {len(figs)} cities")
        return seasonal_data, variability_data, figs

    except Exception as e:
        logger.error(f"Error in analyze_and_plot_weather_data: {e}")
        raise

def process_precipitation_data_by_month(df, year_column='year', month_column='month'):
    """
    Calculate average monthly precipitation by year and city.
    Maps stations to cities and aggregates precipitation data.
    """
    logger = logging.getLogger(__name__)

    try:
        logger.debug("Processing precipitation data by month")

        # Validate required columns
        required_columns = [year_column, month_column, 'station', 'precipitation']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns for precipitation analysis: {missing_columns}")

        # Map stations to cities
        df_copy = df.copy()
        df_copy['city'] = df_copy['station'].map(station_to_city)

        # Check for unmapped stations
        unmapped_count = df_copy['city'].isna().sum()
        if unmapped_count > 0:
            logger.warning(f"Found {unmapped_count} records with unmapped stations, dropping them")
            df_copy = df_copy.dropna(subset=['city'])

        if df_copy.empty:
            raise ValueError("No valid data remaining after mapping stations to cities")

        # Group and calculate averages
        grouped = df_copy.groupby([year_column, month_column, 'city'])
        monthly_avg_precipitation = grouped['precipitation'].mean().reset_index()

        monthly_avg_precipitation.columns = [year_column, month_column, 'city', 'precipitation_mean']

        logger.debug(f"Processed precipitation data: {len(monthly_avg_precipitation)} monthly records")
        return monthly_avg_precipitation

    except Exception as e:
        logger.error(f"Error processing precipitation data by month: {e}")
        raise

def plot_precipitation(data):
    """
    Create line plot of average monthly precipitation for all cities.
    Displays precipitation patterns across 12 months.
    """
    logger = logging.getLogger(__name__)

    try:
        logger.debug("Creating precipitation plot")

        if data is None or data.empty:
            raise ValueError("Data cannot be None or empty for precipitation plotting")

        required_columns = ['city', 'month', 'precipitation_mean']
        missing_columns = [col for col in required_columns if col not in data.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns for precipitation plotting: {missing_columns}")

        fig, ax = plt.subplots(figsize=(14, 8))
        unique_cities = data['city'].unique()

        if len(unique_cities) == 0:
            raise ValueError("No cities found in precipitation data")

        colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_cities)))
        month_names = ['January', 'February', 'March', 'April', 'May', 'June',
                       'July', 'August', 'September', 'October', 'November', 'December']

        for i, city in enumerate(unique_cities):
            try:
                city_data = data[data['city'] == city].groupby('month')['precipitation_mean'].mean().reset_index()

                if not city_data.empty:
                    ax.plot(city_data['month'], city_data['precipitation_mean'],
                            label=city, color=colors[i], marker='o', linestyle='-', markersize=6)
                    logger.debug(f"Plotted precipitation data for {city}")
                else:
                    logger.warning(f"No precipitation data found for {city}")
            except Exception as e:
                logger.error(f"Error plotting precipitation for {city}: {e}")
                continue

        # Customize x-axis
        ax.set_xticks(range(1, 13))
        ax.set_xticklabels(month_names, rotation=45, ha='right')

        ax.set_title('Monthly Average Precipitation by City(1970-2021)', fontsize=16, fontweight='bold')
        ax.set_xlabel('Month')
        ax.set_ylabel('Precipitation (mm)')
        ax.legend(loc='best', bbox_to_anchor=(1.05, 1), borderaxespad=0.)

        plt.tight_layout()
        fig.canvas.draw()
        logger.debug("Precipitation plot created successfully")
        return fig

    except Exception as e:
        logger.error(f"Error creating precipitation plot: {e}")
        raise

def process_total_precipitation_by_year(df, year_column='year'):
    """
    Calculate total annual precipitation by year and city.
    Sums all precipitation values for each city-year combination.
    """
    logger = logging.getLogger(__name__)

    try:
        logger.debug("Processing total precipitation by year")

        # Validate required columns
        required_columns = [year_column, 'precipitation']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns for total precipitation analysis: {missing_columns}")

        df_copy = df.copy()

        # Handle city mapping
        if 'station' in df_copy.columns:
            df_copy['city'] = df_copy['station'].map(station_to_city)

            # Check for unmapped stations
            unmapped_count = df_copy['city'].isna().sum()
            if unmapped_count > 0:
                logger.warning(f"Found {unmapped_count} records with unmapped stations, dropping them")
                df_copy = df_copy.dropna(subset=['city'])

        elif 'city' not in df_copy.columns:
            raise ValueError("DataFrame must contain either 'station' or 'city' column")

        if df_copy.empty:
            raise ValueError("No valid data remaining after processing for total precipitation analysis")

        # Group and calculate totals
        grouped = df_copy.groupby([year_column, 'city'])
        total_precipitation_by_year = grouped['precipitation'].sum().reset_index()

        total_precipitation_by_year.columns = [year_column, 'city', 'total_precipitation']

        logger.debug(f"Processed total precipitation: {len(total_precipitation_by_year)} yearly records")
        return total_precipitation_by_year

    except Exception as e:
        logger.error(f"Error processing total precipitation by year: {e}")
        raise

def plot_total_precipitation_by_year(data):
    """
    Create line plot with trend lines for total annual precipitation by city.
    Shows precipitation changes over time with linear regression slopes.
    """
    logger = logging.getLogger(__name__)

    try:
        logger.debug("Creating total precipitation by year plot")

        if data is None or data.empty:
            raise ValueError("Data cannot be None or empty for total precipitation plotting")

        required_columns = ['year', 'city', 'total_precipitation']
        missing_columns = [col for col in required_columns if col not in data.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns for total precipitation plotting: {missing_columns}")

        fig, ax = plt.subplots(figsize=(14, 8))
        unique_cities = data['city'].unique()

        if len(unique_cities) == 0:
            raise ValueError("No cities found in total precipitation data")

        colors = plt.cm.rainbow(np.linspace(0, 1, len(unique_cities)))
        color_dict = dict(zip(unique_cities, colors))

        try:
            sns.lineplot(data=data, x='year', y='total_precipitation', hue='city',
                        palette=color_dict, ax=ax, marker='o', markersize=6, linestyle='-')
        except Exception as e:
            logger.error(f"Error creating seaborn lineplot: {e}")
            raise

        for i, city in enumerate(unique_cities):
            try:
                city_data = data[data['city'] == city]
                if city_data.empty:
                    logger.warning(f"No data found for {city}")
                    continue

                x = city_data['year'].values
                y = city_data['total_precipitation'].values

                if len(x) < 2:
                    logger.warning(f"Insufficient data points for trend line calculation for {city}")
                    continue

                # Calculate trend line
                z = np.polyfit(x, y, 1)
                p = np.poly1d(z)
                ax.plot(x, p(x), color=colors[i], linestyle='--', alpha=0.5)

                # Calculate and annotate the slope
                slope = z[0]
                ax.annotate(f"Slope: {slope:.2f} mm/year",
                            xy=(x[-1], p(x[-1])),
                            xytext=(5, 0),
                            textcoords='offset points',
                            color=colors[i],
                            fontsize=10,
                            va='center')

                logger.debug(f"Added trend line for {city} with slope {slope:.2f}")

            except Exception as e:
                logger.error(f"Error processing trend line for {city}: {e}")
                continue

        ax.set_title('Total Annual Precipitation by City with Trend Lines', fontsize=16, fontweight='bold')
        ax.set_xlabel('Year')
        ax.set_ylabel('Total Precipitation (mm)')
        ax.legend(title='City', loc='best', bbox_to_anchor=(1.05, 1), borderaxespad=0.)

        plt.tight_layout()
        fig.canvas.draw()
        logger.debug("Total precipitation by year plot created successfully")
        return fig

    except Exception as e:
        logger.error(f"Error creating total precipitation by year plot: {e}")
        raise
   
