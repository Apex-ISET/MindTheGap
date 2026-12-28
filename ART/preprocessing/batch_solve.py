import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ART_ROOT = os.path.dirname(_HERE)
DATA_DIR = os.path.join(ART_ROOT, "src", "data")
CLASSIFIED_DIR = os.environ.get("ART_CLASSIFIED_DIR", os.path.join(ART_ROOT, "classified_data"))
RAW_DIR = os.environ.get("ART_RAW_DIR", os.path.join(ART_ROOT, "raw_data"))

import yaml
import pandas as pd
from DEAL import classify
from extend_groundtruth import extend_groundtruth
import re
import os

def get_date_list(path: str):
    date_list = []
    for file in os.listdir(path):
        if not re.match(r'\d{4}-\d{2}-\d{2}', file):
            raise ValueError("Invalid file name")
        date_list.append(file)
    return date_list

def get_service_list(path: str):
    service_list = []
    for file in os.listdir(path):
        service_list.append(file)
    return service_list


default_columns_value = {
    "anomaly_type":"network_delay",
    "instance":"ts-food-service"
}

base_path = os.path.join(RAW_DIR, "RQ3")
datasets = ["tt_scene1_network", "tt_scene2_load", "tt_scene3_storage"]
classified_data_dir = CLASSIFIED_DIR
dates = [  "2023-01-29",
           "2023-01-30"
        ]

for dataset in datasets:
    dataset_path = os.path.join(base_path, dataset)
    classified_save_dir = os.path.join(classified_data_dir, dataset)

    classify(dataset_path, classified_save_dir)

    dates = get_date_list(dataset_path)
    services = get_service_list(classified_save_dir)

    extend_groundtruth(dataset_path, classified_save_dir, default_columns_value, dates)







