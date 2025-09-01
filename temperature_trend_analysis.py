import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from scrapped_data_analysis import *


def analyze_temperature_trends(df):
    results = []
    figs = []
    for city in df['city'].unique():
        city_data = df[df['city'] == city]
        fig, ax = plt.subplots(figsize=(12, 6))
        
        for season in ['Winter', 'Spring', 'Summer', 'Fall']:
            season_data = city_data[city_data['season'] == season]
             
            if not season_data.empty:
                X = season_data['year'].values.reshape(-1, 1)
                y = season_data['avg_temp'].values
                model = LinearRegression()
                model.fit(X, y)
                
                slope = model.coef_[0]
                intercept = model.intercept_
                r_squared = model.score(X, y)

                ax.scatter(X, y, alpha=0.5, label=f'{season} data')
                ax.plot(X, model.predict(X), '--', label=f'{season} trend (R²={r_squared:.2f})')
                
                # Add text with slope on the trend line
                mid_x = np.mean(X)
                mid_y = model.predict([[mid_x]])[0]
                ax.annotate(f'{slope:.2f}°C/year', 
                           xy=(mid_x, mid_y),
                           xytext=(10, 10),
                           textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.5))
                
                results.append({
                    'city': city,
                    'season': season,
                    'slope': slope,
                    'intercept': intercept,
                    'r_squared': r_squared
                })
        ax.set_title(f'Temperature Trend Analysis - {city}', fontsize=16, fontweight='bold')
        ax.set_xlabel('Year')
        ax.set_ylabel('Average Temperature (°C)')
        ax.legend(loc='best')
        ax.grid(True, linestyle='--', alpha=0.7)
        plt.tight_layout()
        figs.append(fig)
    
    return pd.DataFrame(results), figs