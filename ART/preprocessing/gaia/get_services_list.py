import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ART_ROOT = os.path.dirname(os.path.dirname(_HERE))
DATA_DIR = os.path.join(ART_ROOT, "src", "data")
CLASSIFIED_DIR = os.environ.get("ART_CLASSIFIED_DIR", os.path.join(ART_ROOT, "classified_data"))
RAW_DIR = os.environ.get("ART_RAW_DIR", os.path.join(ART_ROOT, "raw_data"))

import os

from tqdm import tqdm

services = []
base_path  = os.path.join(CLASSIFIED_DIR, "gaia")
for dir in tqdm(os.listdir(base_path)):
    services.append(dir)

print(services)
print(len(services))
