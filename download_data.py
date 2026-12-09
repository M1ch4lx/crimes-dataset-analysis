
from pathlib import Path
import requests

url = "https://data.cityofchicago.org/resource/ijzp-q8t2.csv"

params = {
    "$select": "id,date,year,primary_type,community_area",
    "$where": "year = 2024",
    "$order": "id ASC",
    "$limit": 50000,
}

output = Path("data/raw/chicago_2024_sample.csv")
output.parent.mkdir(parents=True, exist_ok=True)

response = requests.get(url, params=params, timeout=120)
response.raise_for_status()

output.write_bytes(response.content)

print(f"Pobrano dane: {output}")
print(f"Rozmiar pliku: {output.stat().st_size / 1024**2:.2f} MB")