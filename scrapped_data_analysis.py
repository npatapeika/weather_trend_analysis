import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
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
    df['season'] = df[month_column].map(seasons)
    df['city'] = df['station'].map(station_to_city)
    
    grouped = df.groupby([year_column, 'season', 'city'])
    
    result = grouped.agg({
        'min_temp': ['min', 'mean'],
        'max_temp': ['mean', 'max']
    }).reset_index()
    
    result.columns = ['year', 'season', 'city', 'min_temp', 'min_temp_mean', 'max_temp_mean', 'max_temp']
    
    result['avg_temp'] = (result['min_temp_mean'] + result['max_temp_mean']) / 2
    
    return result

def plot_temperature_by_season(data, city):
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
    return fig

def process_variability_weather_data(df, year_column='year', date_column='date'):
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
    result['temperature_variability'] = (result['temperature_variability'] - min_variability) / (max_variability - min_variability)
    
    return result

def plot_temperature_variability(data, city):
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
    return fig


def analyze_and_plot_weather_data(df):
    seasonal_data = process_seasonal_weather_data(df)
    variability_data = process_variability_weather_data(df)
    
    cities = df['station'].map(station_to_city).unique()
    
    figs = []
    for city in cities:
        seasonal_fig = plot_temperature_by_season(seasonal_data, city)
        variability_fig = plot_temperature_variability(variability_data, city)
        figs.append((seasonal_fig, variability_fig))
    
    return seasonal_data, variability_data, figs

def process_precipitation_data_by_month(df,  year_column='year', month_column='month'):

    df['city'] = df['station'].map(station_to_city)
    
    grouped = df.groupby([year_column, month_column, 'city'])
    monthly_avg_precipitation = grouped['precipitation'].mean().reset_index()
    
    monthly_avg_precipitation.columns = [year_column, month_column, 'city', 'precipitation_mean']
       
    return monthly_avg_precipitation

def plot_precipitation(data):
    fig, ax = plt.subplots(figsize=(14, 8))
    colors = plt.cm.rainbow(np.linspace(0, 1, len(data['city'].unique())))
    month_names = ['January', 'February', 'March', 'April', 'May', 'June',
                   'July', 'August', 'September', 'October', 'November', 'December']

    for i, city in enumerate(data['city'].unique()):
        city_data = data[data['city'] == city].groupby('month')['precipitation_mean'].mean().reset_index()
        
        ax.plot(city_data['month'], city_data['precipitation_mean'], 
                label=city, color=colors[i], marker='o', linestyle='-', markersize=6)

    # Customize x-axis
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(month_names, rotation=45, ha='right')

    ax.set_title('Monthly Average Precipitation by City(1970-2021)', fontsize=16, fontweight='bold')
    ax.set_xlabel('Month')
    ax.set_ylabel('Precipitation (mm)')
    ax.legend(loc='best', bbox_to_anchor=(1.05, 1), borderaxespad=0.)

    plt.tight_layout()
    return fig


def process_precipitation_data_by_month(df,  year_column='year', month_column='month'):

    df['city'] = df['station'].map(station_to_city)
    
    grouped = df.groupby([year_column, month_column, 'city'])
    monthly_avg_precipitation = grouped['precipitation'].mean().reset_index()
    
    monthly_avg_precipitation.columns = [year_column, month_column, 'city', 'precipitation_mean']
       
    return monthly_avg_precipitation

def process_total_precipitation_by_year(df, year_column='year'):
  
    if 'station' in df.columns:
        df['city'] = df['station'].map(station_to_city)
    elif 'city' not in df.columns:
        raise ValueError("DataFrame must contain either 'station' or 'city' column")

  
    grouped = df.groupby([year_column, 'city'])
    total_precipitation_by_year = grouped['precipitation'].sum().reset_index()
    
    
    total_precipitation_by_year.columns = [year_column, 'city', 'total_precipitation']
    
    return total_precipitation_by_year

def plot_total_precipitation_by_year(data):
        fig, ax = plt.subplots(figsize=(14, 8))
        colors = plt.cm.rainbow(np.linspace(0, 1, len(data['city'].unique())))
        color_dict = dict(zip(data['city'].unique(), colors))

        sns.lineplot(data=data, x='year', y='total_precipitation', hue='city',
                    palette=color_dict, ax=ax, marker='o', markersize=6, linestyle='-')
        
        for i, city in enumerate(data['city'].unique()):
            city_data = data[data['city'] == city]
            x = city_data['year'].values
            y = city_data['total_precipitation'].values
            
            z = np.polyfit(x, y, 1)
            p = np.poly1d(z)
            ax.plot(x, p(x), color=colors[i], linestyle='--', alpha=0.5)
            
            # Calculate and annotate the slope
            slope = z[0]
            # Place annotation at the last year for each city
            ax.annotate(f"Slope: {slope:.2f} mm/year", 
                        xy=(x[-1], p(x[-1])), 
                        xytext=(5, 0), 
                        textcoords='offset points',
                        color=colors[i],
                        fontsize=10,
                        va='center')

        ax.set_title('Total Annual Precipitation by City with Trend Lines', fontsize=16, fontweight='bold')
        ax.set_xlabel('Year')
        ax.set_ylabel('Total Precipitation (mm)')
        ax.legend(title='City', loc='best', bbox_to_anchor=(1.05, 1), borderaxespad=0.)

        plt.tight_layout()
        return fig
   
