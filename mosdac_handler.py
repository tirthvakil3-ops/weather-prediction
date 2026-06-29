"""
WeatherGuard AI - MOSDAC Data Handler
=======================================
Simplified wrapper around the MOSDAC API for searching and
downloading satellite data from ISRO's MOSDAC platform.

Adapted from the official MOSDAC download API client (mdapi.py).

MOSDAC Datasets Used:
- 3RIMG_L2B_SST: Sea Surface Temperature (INSAT-3DR)
- 3RIMG_L2B_HEM: Hydro-Estimator Rainfall
- 3RIMG_L2B_CMK: Cloud Mask
- 3RIMG_L2B_OLR: Outgoing Longwave Radiation
- 3RIMG_L2B_UTH: Upper Tropospheric Humidity

Prerequisites:
- Register at https://mosdac.gov.in
- Update config.json with your MOSDAC credentials

Author: Tirth & Rahul
"""

import requests
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MOSDAC_DATASETS, RAW_DATA_DIR


class MOSDACHandler:
    """
    Simplified MOSDAC API interface for the WeatherGuard AI project.

    This provides a class-based wrapper around the MOSDAC download API.
    For full functionality (with retry logic, progress bars, etc.),
    use the original mdapi.py script.
    """

    TOKEN_URL = "https://mosdac.gov.in/download_api/gettoken"
    SEARCH_URL = "https://mosdac.gov.in/apios/datasets.json"
    DOWNLOAD_URL = "https://mosdac.gov.in/download_api/download"
    LOGOUT_URL = "https://mosdac.gov.in/download_api/logout"

    def __init__(self, username=None, password=None, config_path=None):
        """
        Initialize with MOSDAC credentials.

        Parameters:
        -----------
        username : str
            MOSDAC registered email
        password : str
            MOSDAC password
        config_path : str
            Path to config.json (alternative to direct credentials)
        """
        if config_path:
            with open(config_path, 'r') as f:
                config = json.load(f)
            creds = config.get('user_credentials', {})
            self.username = creds.get('username/email', '')
            self.password = creds.get('password', '')
        else:
            self.username = username or ''
            self.password = password or ''

        self.access_token = None
        self.refresh_token = None
        self.download_dir = os.path.join(RAW_DATA_DIR, "mosdac")
        os.makedirs(self.download_dir, exist_ok=True)

    def login(self):
        """
        Authenticate with MOSDAC API and obtain access token.

        Returns:
        --------
        bool : True if login successful
        """
        if not self.username or self.username == 'your_username':
            print("[MOSDAC] ⚠️ No valid credentials. Register at https://mosdac.gov.in")
            print("[MOSDAC] Update config.json with your username and password.")
            return False

        try:
            response = requests.post(self.TOKEN_URL, json={
                'username': self.username,
                'password': self.password,
            }, timeout=15)

            if response.status_code == 200:
                data = response.json()
                self.access_token = data.get('access_token')
                self.refresh_token = data.get('refresh_token')
                print(f"[MOSDAC] ✅ Login successful! Hello {self.username}")
                return True

            elif response.status_code == 401:
                print("[MOSDAC] ❌ Invalid credentials.")
                return False
            else:
                print(f"[MOSDAC] ❌ Login failed: HTTP {response.status_code}")
                return False

        except requests.exceptions.RequestException as e:
            print(f"[MOSDAC] ❌ Connection error: {e}")
            return False

    def search(self, dataset_id, start_date, end_date, count=10):
        """
        Search for satellite data files on MOSDAC.

        Parameters:
        -----------
        dataset_id : str
            MOSDAC dataset identifier (e.g., '3RIMG_L2B_SST')
        start_date : str
            Start date (YYYY-MM-DD)
        end_date : str
            End date (YYYY-MM-DD)
        count : int
            Maximum number of results

        Returns:
        --------
        dict : Search results with file list
        """
        params = {
            'datasetId': dataset_id,
            'startTime': start_date,
            'endTime': end_date,
            'count': count,
        }

        try:
            response = requests.get(self.SEARCH_URL, params=params, timeout=15)
            if response.status_code == 200:
                data = response.json()
                total = data.get('totalResults', 0)
                entries = data.get('entries', [])
                print(f"[MOSDAC] Found {total} files for {dataset_id} "
                      f"({start_date} to {end_date})")
                return data
            else:
                print(f"[MOSDAC] Search failed: HTTP {response.status_code}")
                return None
        except requests.exceptions.RequestException as e:
            print(f"[MOSDAC] Search error: {e}")
            return None

    def download_file(self, record_id, filename):
        """
        Download a specific satellite data file.

        Parameters:
        -----------
        record_id : str
            MOSDAC record ID from search results
        filename : str
            Filename to save as

        Returns:
        --------
        str : Path to downloaded file, or None on failure
        """
        if not self.access_token:
            print("[MOSDAC] Not logged in. Call login() first.")
            return None

        headers = {"Authorization": f"Bearer {self.access_token}"}
        params = {"id": record_id}

        try:
            response = requests.get(self.DOWNLOAD_URL, headers=headers,
                                   params=params, stream=True, timeout=30)

            if response.status_code == 200:
                filepath = os.path.join(self.download_dir, filename)
                total_size = int(response.headers.get('Content-Length', 0))

                with open(filepath, 'wb') as f:
                    downloaded = 0
                    for chunk in response.iter_content(chunk_size=1048576):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)

                size_mb = os.path.getsize(filepath) / (1024 * 1024)
                print(f"[MOSDAC] ✅ Downloaded: {filename} ({size_mb:.2f} MB)")
                return filepath

            elif response.status_code == 401:
                print("[MOSDAC] Token expired. Please re-login.")
                return None
            else:
                print(f"[MOSDAC] Download failed: HTTP {response.status_code}")
                return None

        except requests.exceptions.RequestException as e:
            print(f"[MOSDAC] Download error: {e}")
            return None

    def logout(self):
        """Logout from MOSDAC API."""
        if self.username:
            try:
                requests.post(self.LOGOUT_URL,
                            json={"username": self.username}, timeout=5)
                print(f"[MOSDAC] Logged out. Goodbye {self.username}!")
            except Exception:
                pass

    def get_available_datasets(self):
        """List all configured MOSDAC datasets."""
        print("\n[MOSDAC] Available dataset IDs:")
        for name, dataset_id in MOSDAC_DATASETS.items():
            print(f"  {name}: {dataset_id}")
        return MOSDAC_DATASETS


# Usage example
if __name__ == "__main__":
    handler = MOSDACHandler(config_path="config.json")
    handler.get_available_datasets()

    # Try to login and search
    if handler.login():
        results = handler.search("3RIMG_L2B_SST", "2024-01-01", "2024-01-01", count=5)
        if results and results.get('entries'):
            print(f"\nSample files:")
            for entry in results['entries'][:3]:
                print(f"  {entry['identifier']}")
        handler.logout()
    else:
        print("\n[INFO] To use MOSDAC data:")
        print("  1. Register at https://mosdac.gov.in")
        print("  2. Update config.json with your credentials")
        print("  3. Run this script again")
