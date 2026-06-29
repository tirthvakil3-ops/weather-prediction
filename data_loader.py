"""
WeatherGuard AI - Real Weather Data Downloader
================================================
Downloads REAL historical weather data from the Open-Meteo Archive API
for 10 major Indian cities. This is actual meteorological data, not
synthetic or sample data.

Open-Meteo provides free access to historical weather data without
requiring an API key. Data comes from ERA5 reanalysis and national
weather services.

API Documentation: https://open-meteo.com/en/docs/historical-weather-api
"""

import requests
import pandas as pd
import numpy as np
import os
import time
import sys

# Add parent directory to path for config import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    CITIES, OPEN_METEO_HISTORICAL_URL, OPEN_METEO_FORECAST_URL,
    HOURLY_VARIABLES, DAILY_VARIABLES,
    HISTORICAL_START_DATE, HISTORICAL_END_DATE,
    RAW_DATA_DIR, WMO_WEATHER_CODES
)


class WeatherDataLoader:
    """
    Downloads and loads REAL weather data from Open-Meteo API.

    Why Open-Meteo?
    - Free and open-source, no API key needed
    - Provides real ERA5 reanalysis data (same data used by researchers worldwide)
    - Hourly resolution for Indian cities
    - Includes all key meteorological variables

    This serves as Track A (immediate real data). MOSDAC satellite data
    (Track B) is handled separately in mosdac_handler.py.
    """

    def __init__(self):
        self.cities = CITIES
        self.base_url = OPEN_METEO_HISTORICAL_URL
        self.forecast_url = OPEN_METEO_FORECAST_URL
        self.raw_dir = os.path.join(RAW_DATA_DIR, "kaggle")  # Store downloaded CSVs here

    def download_city_data(self, city_name, start_date=None, end_date=None,
                           granularity="daily"):
        """
        Download REAL historical weather data for a specific Indian city.

        Parameters:
        -----------
        city_name : str
            Name of the city (must be in CITIES config)
        start_date : str
            Start date in YYYY-MM-DD format (default: 2021-01-01)
        end_date : str
            End date in YYYY-MM-DD format (default: 2024-12-31)
        granularity : str
            'hourly' or 'daily'

        Returns:
        --------
        pd.DataFrame : Real weather data with datetime index
        """
        if city_name not in self.cities:
            raise ValueError(f"City '{city_name}' not found. Available: {list(self.cities.keys())}")

        city = self.cities[city_name]
        start = start_date or HISTORICAL_START_DATE
        end = end_date or HISTORICAL_END_DATE

        print(f"[DOWNLOADING] Real weather data for {city_name} "
              f"({city['lat']}°N, {city['lon']}°E) from {start} to {end}...")

        # Build API request parameters
        params = {
            "latitude": city["lat"],
            "longitude": city["lon"],
            "start_date": start,
            "end_date": end,
            "timezone": "Asia/Kolkata",
        }

        if granularity == "hourly":
            params["hourly"] = ",".join(HOURLY_VARIABLES)
        else:
            params["daily"] = ",".join(DAILY_VARIABLES)

        # Make the API request
        try:
            response = requests.get(self.base_url, params=params, timeout=60)
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.RequestException as e:
            print(f"[ERROR] Failed to download data for {city_name}: {e}")
            return None

        # Parse the JSON response into a DataFrame
        if granularity == "hourly":
            df = pd.DataFrame(data["hourly"])
            df["time"] = pd.to_datetime(df["time"])
            df = df.rename(columns={"time": "datetime"})
        else:
            df = pd.DataFrame(data["daily"])
            df["time"] = pd.to_datetime(df["time"])
            df = df.rename(columns={"time": "date"})

        # Add city metadata
        df["city"] = city_name
        df["latitude"] = city["lat"]
        df["longitude"] = city["lon"]
        df["state"] = city["state"]

        # Map weather codes to descriptions (for hourly data)
        if "weather_code" in df.columns:
            df["weather_description"] = df["weather_code"].map(WMO_WEATHER_CODES)
            df["weather_description"] = df["weather_description"].fillna("Unknown")

        print(f"[SUCCESS] Downloaded {len(df)} records for {city_name}")
        return df

    def download_all_cities(self, granularity="daily", save_csv=True):
        """
        Download REAL weather data for all 10 Indian cities and combine.

        This downloads approximately 4 years × 365 days × 10 cities = 14,600
        real weather observations.

        Parameters:
        -----------
        granularity : str
            'hourly' or 'daily'
        save_csv : bool
            If True, save the combined dataset as CSV

        Returns:
        --------
        pd.DataFrame : Combined weather data for all cities
        """
        all_data = []

        for i, city_name in enumerate(self.cities.keys(), 1):
            print(f"\n{'='*60}")
            print(f"[{i}/{len(self.cities)}] Downloading {city_name}...")
            print(f"{'='*60}")

            df = self.download_city_data(city_name, granularity=granularity)

            if df is not None:
                all_data.append(df)

            # Respectful API usage - small delay between requests
            if i < len(self.cities):
                print("[WAITING] 2 seconds before next request...")
                time.sleep(2)

        if not all_data:
            print("[ERROR] No data was downloaded!")
            return None

        # Combine all city data into a single DataFrame
        combined_df = pd.concat(all_data, ignore_index=True)

        print(f"\n{'='*60}")
        print(f"[COMPLETE] Total records downloaded: {len(combined_df):,}")
        print(f"[COMPLETE] Cities covered: {combined_df['city'].nunique()}")
        print(f"[COMPLETE] Date range: {combined_df.iloc[:, 0].min()} to {combined_df.iloc[:, 0].max()}")
        print(f"[COMPLETE] Columns: {list(combined_df.columns)}")
        print(f"{'='*60}")

        # Save as CSV
        if save_csv:
            os.makedirs(self.raw_dir, exist_ok=True)
            filename = f"india_weather_{granularity}_real_data.csv"
            filepath = os.path.join(self.raw_dir, filename)
            combined_df.to_csv(filepath, index=False)
            size_mb = os.path.getsize(filepath) / (1024 * 1024)
            print(f"[SAVED] {filepath} ({size_mb:.2f} MB)")

        return combined_df

    def search_city(self, query):
        """
        Search for a location using OpenStreetMap Nominatim API.
        This provides Google Maps-like coverage for even the smallest villages.
        Returns the top match with its latitude and longitude.
        """
        url = "https://nominatim.openstreetmap.org/search"
        params = {
            "q": query,
            "format": "json",
            "limit": 1
        }
        headers = {
            'User-Agent': 'WeatherGuardAI/1.0 (BTech Project)'
        }
        
        try:
            response = requests.get(url, params=params, headers=headers, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            if data and len(data) > 0:
                result = data[0]
                return {
                    'name': result.get("display_name", query).split(',')[0],
                    'lat': float(result["lat"]),
                    'lon': float(result["lon"]),
                    'state': '',
                    'country': ''
                }
            return None
        except Exception as e:
            print(f"Error geocoding city: {e}")
            return None

    def download_current_forecast(self, city_name, lat=None, lon=None):
        """
        Download REAL current weather + 7-day forecast for a city.
        This is used by the live dashboard.

        Returns:
        --------
        dict : Contains 'current' and 'forecast' DataFrames
        """
        if lat is not None and lon is not None:
            # Custom coordinates
            city_lat = lat
            city_lon = lon
        elif city_name in self.cities:
            # Predefined city
            city_lat = self.cities[city_name]["lat"]
            city_lon = self.cities[city_name]["lon"]
        else:
            raise ValueError(f"City '{city_name}' not found and no coordinates provided.")

        params = {
            "latitude": city_lat,
            "longitude": city_lon,
            "current": "temperature_2m,relative_humidity_2m,apparent_temperature,"
                       "precipitation,rain,weather_code,cloud_cover,"
                       "surface_pressure,wind_speed_10m,wind_direction_10m,"
                       "wind_gusts_10m",
            "hourly": ",".join(HOURLY_VARIABLES),
            "daily": ",".join(DAILY_VARIABLES),
            "timezone": "Asia/Kolkata",
            "forecast_days": 7,
        }

        try:
            response = requests.get(self.forecast_url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()
        except requests.exceptions.RequestException as e:
            print(f"[ERROR] Failed to fetch forecast for {city_name}: {e}")
            return None

        result = {
            "current": data.get("current", {}),
            "hourly": pd.DataFrame(data.get("hourly", {})),
            "daily": pd.DataFrame(data.get("daily", {})),
            "city": city_name,
            "latitude": city_lat,
            "longitude": city_lon,
        }

        return result

    def load_saved_data(self, granularity="daily"):
        """
        Load previously downloaded real weather data from CSV.

        Returns:
        --------
        pd.DataFrame : The saved weather dataset
        """
        filename = f"india_weather_{granularity}_real_data.csv"
        filepath = os.path.join(self.raw_dir, filename)

        if not os.path.exists(filepath):
            print(f"[INFO] No saved data found at {filepath}")
            print("[INFO] Run download_all_cities() first to fetch real data.")
            return None

        df = pd.read_csv(filepath)
        date_col = "datetime" if granularity == "hourly" else "date"
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col])

        print(f"[LOADED] {len(df):,} records from {filepath}")
        return df

    def get_data_summary(self, df):
        """
        Print a comprehensive summary of the downloaded real data.
        Useful for the research paper's Data Description section.
        """
        print("\n" + "=" * 70)
        print("WEATHERGUARD AI - REAL DATA SUMMARY")
        print("=" * 70)
        print(f"Total Records:     {len(df):,}")
        print(f"Cities:            {df['city'].nunique()} ({', '.join(df['city'].unique())})")
        print(f"Features:          {len(df.columns)}")
        print(f"Missing Values:    {df.isnull().sum().sum():,} "
              f"({df.isnull().sum().sum() / df.size * 100:.2f}%)")
        print(f"\nColumn Types:")
        print(df.dtypes.to_string())
        print(f"\nStatistical Summary:")
        print(df.describe().to_string())
        print("=" * 70)


# ============================================================
# MOSDAC HDF5 DATA READER (for satellite data integration)
# ============================================================
class MOSDACDataReader:
    """
    Reads real MOSDAC satellite data files (HDF5 format).

    MOSDAC provides satellite data from INSAT-3D/3DR in HDF5 format.
    This class extracts geophysical parameters (SST, rainfall, cloud mask)
    from downloaded HDF5 files.

    Note: You need to download files first using mdapi.py with valid
    MOSDAC credentials.
    """

    def __init__(self, mosdac_data_dir=None):
        self.data_dir = mosdac_data_dir or os.path.join(RAW_DATA_DIR, "mosdac")

    def read_hdf5_file(self, filepath):
        """
        Read a MOSDAC HDF5 satellite file and extract its datasets.

        Parameters:
        -----------
        filepath : str
            Path to the HDF5 file

        Returns:
        --------
        dict : Dictionary of dataset_name -> numpy_array
        """
        try:
            import h5py
        except ImportError:
            print("[ERROR] h5py not installed. Run: pip install h5py")
            return None

        if not os.path.exists(filepath):
            print(f"[ERROR] File not found: {filepath}")
            return None

        datasets = {}
        with h5py.File(filepath, 'r') as f:
            print(f"\n[MOSDAC] Reading: {os.path.basename(filepath)}")
            print(f"[MOSDAC] File size: {os.path.getsize(filepath) / (1024*1024):.2f} MB")

            def extract_datasets(name, obj):
                if isinstance(obj, h5py.Dataset):
                    datasets[name] = np.array(obj)
                    print(f"  Dataset: {name} | Shape: {obj.shape} | Dtype: {obj.dtype}")

            f.visititems(extract_datasets)

            # Extract metadata/attributes
            metadata = dict(f.attrs)
            datasets["_metadata"] = metadata

        print(f"[MOSDAC] Extracted {len(datasets) - 1} datasets")
        return datasets

    def list_available_files(self):
        """List all MOSDAC HDF5 files in the data directory."""
        if not os.path.exists(self.data_dir):
            print(f"[INFO] MOSDAC data directory not found: {self.data_dir}")
            print("[INFO] Download files using mdapi.py first.")
            return []

        files = []
        for f in os.listdir(self.data_dir):
            if f.endswith(('.h5', '.hdf5', '.hdf', '.nc')):
                filepath = os.path.join(self.data_dir, f)
                size_mb = os.path.getsize(filepath) / (1024 * 1024)
                files.append({"filename": f, "size_mb": round(size_mb, 2)})

        if files:
            print(f"\n[MOSDAC] Found {len(files)} satellite data files:")
            for f in files:
                print(f"  {f['filename']} ({f['size_mb']} MB)")
        else:
            print("[MOSDAC] No satellite data files found.")
            print("[MOSDAC] Download from MOSDAC using mdapi.py with valid credentials.")

        return files


# ============================================================
# MAIN - Download real data when script is run directly
# ============================================================
if __name__ == "__main__":
    print("=" * 70)
    print("WEATHERGUARD AI - REAL WEATHER DATA DOWNLOADER")
    print("Downloading actual weather data for 10 Indian cities")
    print("Source: Open-Meteo API (ERA5 Reanalysis Data)")
    print("=" * 70)

    loader = WeatherDataLoader()

    # Download REAL daily data for all cities (2021-2024)
    print("\n[STEP 1] Downloading DAILY weather data...")
    daily_df = loader.download_all_cities(granularity="daily", save_csv=True)

    if daily_df is not None:
        loader.get_data_summary(daily_df)

    # Download REAL hourly data for all cities (2021-2024)
    print("\n[STEP 2] Downloading HOURLY weather data...")
    hourly_df = loader.download_all_cities(granularity="hourly", save_csv=True)

    if hourly_df is not None:
        loader.get_data_summary(hourly_df)

    print("\n[DONE] Real weather data download complete!")
    print("Files saved in: data/raw/kaggle/")
