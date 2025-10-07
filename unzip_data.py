import zipfile
from pathlib import Path

zip_path = Path("data/raw/global-energy-forecasting-competition-2012-load-forecasting.zip")
extract_to = zip_path.parent

with zipfile.ZipFile(zip_path, "r") as zip_ref:
    zip_ref.extractall(extract_to)

print("Extraction complete!")