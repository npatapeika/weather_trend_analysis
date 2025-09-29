import pandas as pd
import numpy as np
import logging
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
from scrapped_data_analysis import *


def analyze_temperature_trends(df):
    """
    Perform linear regression analysis on temperature trends by city and season.
    Calculates slopes, R-squared values, and creates scatter plots with trend lines.
    """
    logger = logging.getLogger(__name__)

    try:
        logger.debug("Starting temperature trend analysis")

        if df is None or df.empty:
            raise ValueError("DataFrame cannot be None or empty for temperature trend analysis")

        # Validate required columns
        required_columns = ['city', 'season', 'year', 'avg_temp']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns for temperature trend analysis: {missing_columns}")

        results = []
        figs = []
        unique_cities = df['city'].unique()

        if len(unique_cities) == 0:
            raise ValueError("No cities found in temperature trend data")

        logger.debug(f"Analyzing temperature trends for {len(unique_cities)} cities")

        for city in unique_cities:
            try:
                logger.debug(f"Processing temperature trends for {city}")
                city_data = df[df['city'] == city]

                if city_data.empty:
                    logger.warning(f"No data found for {city}")
                    continue

                fig, ax = plt.subplots(figsize=(12, 6))

                for season in ['Winter', 'Spring', 'Summer', 'Fall']:
                    try:
                        season_data = city_data[city_data['season'] == season]

                        if not season_data.empty and len(season_data) >= 2:
                            X = season_data['year'].values.reshape(-1, 1)
                            y = season_data['avg_temp'].values

                            # Check for valid temperature values
                            if np.isnan(y).all():
                                logger.warning(f"All temperature values are NaN for {city} in {season}")
                                continue

                            # Remove NaN values
                            valid_mask = ~np.isnan(y)
                            X_valid = X[valid_mask]
                            y_valid = y[valid_mask]

                            if len(X_valid) < 2:
                                logger.warning(f"Insufficient valid data points for {city} in {season}")
                                continue

                            # Fit linear regression model
                            model = LinearRegression()
                            model.fit(X_valid, y_valid)

                            slope = model.coef_[0]
                            intercept = model.intercept_
                            r_squared = model.score(X_valid, y_valid)

                            # Create plots
                            ax.scatter(X_valid, y_valid, alpha=0.5, label=f'{season} data')
                            ax.plot(X_valid, model.predict(X_valid), '--', label=f'{season} trend (R²={r_squared:.2f})')

                            # Add text with slope on the trend line
                            mid_x = np.mean(X_valid)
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

                            logger.debug(f"Processed {season} trend for {city}: slope={slope:.3f}, R²={r_squared:.3f}")

                        else:
                            logger.warning(f"Insufficient data for {city} in {season}: {len(season_data)} records")

                    except Exception as e:
                        logger.error(f"Error processing {season} data for {city}: {e}")
                        continue

                # Finalize plot
                if results:  # Only create plot if we have results
                    ax.set_title(f'Temperature Trend Analysis - {city}', fontsize=16, fontweight='bold')
                    ax.set_xlabel('Year')
                    ax.set_ylabel('Average Temperature (°C)')
                    ax.legend(loc='best')
                    ax.grid(True, linestyle='--', alpha=0.7)
                    plt.tight_layout()
                    fig.canvas.draw()
                    figs.append(fig)
                    logger.debug(f"Created temperature trend plot for {city}")
                else:
                    plt.close(fig)  # Close empty figure
                    logger.warning(f"No valid trends found for {city}, skipping plot")

            except Exception as e:
                logger.error(f"Error processing city {city}: {e}")
                continue

        if not results:
            logger.error("No temperature trend results generated")
            raise ValueError("No valid temperature trend data could be processed")

        logger.info(f"Temperature trend analysis completed: {len(results)} trends from {len(figs)} cities")
        return pd.DataFrame(results), figs

    except Exception as e:
        logger.error(f"Error in temperature trend analysis: {e}")
        raise