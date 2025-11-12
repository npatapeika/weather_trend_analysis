# Underground Weather Data Analysis

A comprehensive Python project for analyzing historical weather data from underground weather stations across major U.S. cities.

## Features

- **Data Scraping**: Automated collection of weather data from NCEI/NCDC APIs
- **Data Processing**: Parse and clean weather data from multiple sources
- **Statistical Analysis**: Temperature trend analysis and seasonal pattern detection
- **Visualization**: Generate comprehensive charts for temperature and precipitation patterns
- **Multi-City Support**: Analyze data from Los Angeles, Chicago, Houston, Phoenix, and New York City

## Project Structure

```
├── main.py                       # Main analysis script
├── data_functions.py            # Database connection and data retrieval
├── scrapped_data_analysis.py    # Data processing and visualization
├── temperature_trend_analysis.py # Statistical trend analysis
├── underground_scraper.py       # Weather data scraping utilities
├── underground_parser.py        # JSON to CSV data parsing
├── requirements.txt             # Python dependencies
├── .env.example                # Environment variables template
├── athena_config.template.json  # AWS configuration template
└── README.md                   # This file
```

## Installation

### Prerequisites

- Python 3.7 or higher
- AWS Athena account (for database queries)
- NCDC API token (optional, for data scraping)

### Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd underground_weather_data
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   ```bash
   cp .env.example .env
   ```
   
   Edit `.env` with your actual configuration:
   ```env
   # AWS Configuration
   AWS_ACCESS_KEY_ID=your_aws_access_key_here
   AWS_SECRET_ACCESS_KEY=your_aws_secret_key_here
   AWS_REGION=us-east-1
   
   # S3 Configuration
   S3_BUCKET=your-s3-bucket-name
   ATHENA_RESULTS_BUCKET=s3://your-athena-results-bucket/
   
   # Database Configuration
   UNDERGROUND_WEATHER_TABLE=underground_weather.underground_weather
   
   # API Tokens (optional)
   NCDC_API_TOKEN=your_ncdc_api_token_here
   
   # Data Directories
   STATIONS_DATA_DIR=all_stations
   ```

## Usage

### Data Analysis (Main Script)

Run the complete analysis pipeline:

```bash
python main.py
```

This will:
- Connect to AWS Athena
- Retrieve weather data (1970-2021)
- Process seasonal and trend data
- Generate visualizations
- Display interactive plots

### Individual Components

#### Data Scraping

Collect raw weather data from APIs:

```bash
python underground_scraper.py
```

#### Data Parsing

Convert JSON files to CSV format:

```bash
python underground_parser.py
```

## Configuration

### Environment Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `AWS_ACCESS_KEY_ID` | AWS Access Key | `AKIA...` |
| `AWS_SECRET_ACCESS_KEY` | AWS Secret Key | `xyz123...` |
| `AWS_REGION` | AWS Region | `us-east-1` |
| `ATHENA_RESULTS_BUCKET` | S3 bucket for Athena results | `s3://my-athena-results/` |
| `UNDERGROUND_WEATHER_TABLE` | Athena table name | `weather.underground_data` |
| `NCDC_API_TOKEN` | NCDC API token | `abc123...` |
| `STATIONS_DATA_DIR` | Directory for station data | `all_stations` |

### Supported Weather Stations

| Station ID | City | Description |
|------------|------|-------------|
| USW00023174 | Los Angeles | Los Angeles International Airport |
| USW00094846 | Chicago | Chicago O'Hare International Airport |
| USW00012960 | Houston | Houston Intercontinental Airport |
| USW00023183 | Phoenix | Phoenix Sky Harbor International Airport |
| USC00186350 | New York City | Central Park Weather Station |

## Data Analysis Features

### Temperature Analysis
- Seasonal temperature patterns
- Long-term trend analysis using linear regression
- Temperature variability calculations
- Comparative analysis across cities

### Precipitation Analysis
- Monthly precipitation averages
- Annual precipitation totals
- Trend analysis with slope calculations

### Visualizations
- Seasonal temperature plots
- Temperature variability charts
- Precipitation pattern visualizations
- Statistical trend overlays

## Error Handling

The project includes comprehensive error handling for:
- Database connection failures
- Missing or corrupted data files
- Invalid API responses
- Configuration errors
- Data validation issues

## Development

### Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

### Code Style

- Follow PEP 8 guidelines
- Use descriptive variable names
- Add docstrings to functions
- Handle errors explicitly

## Troubleshooting

### Common Issues

**Database Connection Errors:**
- Verify AWS credentials in `.env`
- Check Athena table permissions
- Ensure S3 results bucket exists

**Missing Data:**
- Check if station data directories exist
- Verify API tokens are valid
- Review data date ranges

**Visualization Issues:**
- Ensure matplotlib backend is configured
- Check data completeness before plotting
- Verify city mappings in analysis modules

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- NOAA National Centers for Environmental Information (NCEI)
- National Climatic Data Center (NCDC)
- AWS Athena for data querying capabilities