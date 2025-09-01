import json
import csv
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

def parse_detailed_json(data):
    results = data['results']
    date = datetime.strptime(results[0]['date'], "%Y-%m-%dT%H:%M:%S").strftime("%Y-%m-%d")
    station = results[0]['station'].split(':')[1]
    values = {result['datatype']: float(result['value'])
              for result in results
              if result['datatype'] in ['TMIN', 'TMAX', 'PRCP']}
    return {
        'date': date,
        'station': station,
        'TMIN': values.get('TMIN'),
        'TMAX': values.get('TMAX'),
        'PRCP': values.get('PRCP')
    }

def parse_summarized_json(data):
    item = data[0]
    return {
        'date': item['DATE'],
        'station': item['STATION'],
        'TMIN': float(item['TMIN']),
        'TMAX': float(item['TMAX']),
        'PRCP': float(item['PRCP'])
    }

def parse_json_file(filename):
    with open(filename, 'r', encoding='utf-8') as file:
        data = json.load(file)
    
    if isinstance(data, list):
        return parse_summarized_json(data)
    elif 'results' in data:
        return parse_detailed_json(data)
    else:
        raise ValueError(f"Unknown JSON format in file: {filename}")

def process_station_data(station_folder, output_file):
    with open(output_file, 'w', newline='') as out_file:
        csv_writer = csv.writer(out_file)
        csv_writer.writerow(['date', 'min_temp', 'max_temp', 'precipitation'])

        for file in [f for f in os.listdir(station_folder) if f.endswith('.json')]:
            json_filename = os.path.join(station_folder, file)
            
            try:
                row = parse_json_file(json_filename)
                csv_writer.writerow([
                    row['date'],
                    row['TMIN'],
                    row['TMAX'],
                    row['PRCP']
                ])
                print(f"Date: {row['date']}, Data: {[row['TMIN'], row['TMAX'], row['PRCP']]}")
            except Exception as e:
                print(f"Error processing {json_filename}: {str(e)}")

    print(f"Parsing complete for station {os.path.basename(station_folder)}. Output saved to {output_file}")

def main():
    stations = [
        'USW00023174',  # Los Angeles
        'USW00094846',  # Chicago
        'USW00012960',  # Houston
        'USW00023183',  # Phoenix
        'USC00186350',  # New York City
    ]

    # Use environment variable or default to relative path
    base_directory = os.getenv('STATIONS_DATA_DIR', 'all_stations')
    
    # Convert to absolute path if it's relative
    if not os.path.isabs(base_directory):
        base_directory = os.path.join(os.getcwd(), base_directory)

    for station in stations:
        station_folder = os.path.join(base_directory, station)
        output_file = f"{station}.csv"
        
        if os.path.exists(station_folder):
            print(f"Processing station: {station}")
            process_station_data(station_folder, output_file)
        else:
            print(f"Folder not found for station: {station}")
            print(f"Expected path: {station_folder}")

if __name__ == "__main__":
    main()