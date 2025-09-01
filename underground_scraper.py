import os
import time
from datetime import datetime, timedelta
import requests
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry
import json
from dotenv import load_dotenv

load_dotenv()

def create_session_with_retries():
    session = requests.Session()
    retries = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount('https://', HTTPAdapter(max_retries=retries))
    return session

class WeatherSource:
    def __init__(self, name, api_endpoint, api_token, params_func):
        self.name = name
        self.api_endpoint = api_endpoint
        self.api_token = api_token
        self.params_func = params_func

    def get_params(self, station, date):
        return self.params_func(station, date)

def ncei_params(station, date):
    return {
        'dataset': 'daily-summaries',
        'stations': station,
        'startDate': date.strftime('%Y-%m-%d'),
        'endDate': date.strftime('%Y-%m-%d'),
        'dataTypes': 'TMAX,TMIN,PRCP',
        'format': 'json',
        'units': 'metric'
    }

def ncdc_params(station, date):
    return {
        'datasetid': 'GHCND',
        'stationid': f'GHCND:{station}',
        'startdate': date.strftime('%Y-%m-%d'),
        'enddate': date.strftime('%Y-%m-%d'),
        'limit': 1000,
        'units': 'metric'
    }

WEATHER_SOURCES = [
    WeatherSource('NCEI', 'https://www.ncei.noaa.gov/access/services/data/v1', None, ncei_params),
    WeatherSource('NCDC', 'https://www.ncdc.noaa.gov/cdo-web/api/v2/data', os.getenv('NCDC_API_TOKEN'), ncdc_params),
]

def scrape_station(station):
    start_date = datetime(1980, 1, 1)
    end_date = datetime(2021, 12, 31)
    current_date = start_date

    os.makedirs(station, exist_ok=True)

    session = create_session_with_retries()

    while current_date <= end_date:
        out_file_name = f'{station}/{current_date.year}-{current_date.month:02d}-{current_date.day:02d}.json'

        if os.path.exists(out_file_name):
            print(f"Skipping {station}:{current_date} - File already exists")
            yield {
                "station": station,
                "date": current_date,
                "status": "skipped",
                "file": out_file_name
            }
            current_date += timedelta(days=1)
            continue

        if current_date.day == 1:
            print(f"Scraping {station}:{current_date}")

        success = False
        for source in WEATHER_SOURCES:
            headers = {'token': source.api_token} if source.api_token else {}
            params = source.get_params(station, current_date)

            retries = 3
            while not success and retries > 0:
                try:
                    response = session.get(source.api_endpoint, headers=headers, params=params, timeout=30)
                    response.raise_for_status()
                    data = response.json()

                    with open(out_file_name, 'w', encoding='utf-8') as out_file:
                        json.dump(data, out_file, ensure_ascii=False, indent=2)

                    success = True
                    print(f"Successfully scraped {station}:{current_date} using {source.name}")
                    break
                except requests.RequestException as e:
                    print(f"Error scraping {station} on {current_date} using {source.name}: {e}")
                    retries -= 1
                    time.sleep(10)  # Increased wait time between retries

            if success:
                break

        yield {
            "station": station,
            "date": current_date,
            "status": "success" if success else "failure",
            "file": out_file_name if success else None
        }

        current_date += timedelta(days=1)
        time.sleep(2)  # Increased delay between requests

def main():
    stations = [
            
         'USW00012960',  # Houston
         'USW00023183',  # Phoenix
         'USW00023174',  # Los Angeles
         'USW00094846',  # Chicago
         'USC00186350',  # New York City
    ]

    results = {}
    for station in stations:
        for station_results in scrape_station(station):
            if station not in results:
                results[station] = []
            results[station].append(station_results)

    for station_results in results.values():
        for result in station_results:
            print(f"Station: {result['station']}, Date: {result['date']}, Status: {result['status']}")

if __name__ == "__main__":
    main()


    