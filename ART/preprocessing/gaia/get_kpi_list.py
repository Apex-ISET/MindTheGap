import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ART_ROOT = os.path.dirname(os.path.dirname(_HERE))
DATA_DIR = os.path.join(ART_ROOT, "src", "data")
CLASSIFIED_DIR = os.environ.get("ART_CLASSIFIED_DIR", os.path.join(ART_ROOT, "classified_data"))
RAW_DIR = os.environ.get("ART_RAW_DIR", os.path.join(ART_ROOT, "raw_data"))

import pandas as pd
import os
from tqdm import tqdm

base_path = os.path.join(CLASSIFIED_DIR, "gaia")
metric_files = []
for root, dirs, files  in os.walk(base_path):
    for file in files:
        if file.find("metric") != -1 and file.find(".csv") != -1:
            metric_files.append(os.path.join(root, file))

kpi_list = []
for metric_file in tqdm(metric_files):
    df = pd.read_csv(metric_file)
    kpi_list.extend(list(set(df['kpi_name'].tolist())))

kpi_list = list(set(kpi_list))
print(len(kpi_list))
print(kpi_list)
