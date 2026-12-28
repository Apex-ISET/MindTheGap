import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ART_ROOT = os.path.dirname(_HERE)
DATA_DIR = os.path.join(ART_ROOT, "src", "data")
CLASSIFIED_DIR = os.environ.get("ART_CLASSIFIED_DIR", os.path.join(ART_ROOT, "classified_data"))
RAW_DIR = os.environ.get("ART_RAW_DIR", os.path.join(ART_ROOT, "raw_data"))

import os
import pickle
from datetime import datetime

import pandas as pd


def get_files(root):
    __files = []
    for root, dirs, files in os.walk(root):
        for file in files:
            if file.find('groundtruth') != -1 and file.endswith('.csv'):
                __files.append(os.path.join(root, file))
    return __files

datadir = os.path.join(RAW_DIR, "new_GAIA")
files = get_files(datadir)
groundtruth_df = pd.concat([pd.read_csv(file) for file in files])
groundtruth_df['timestamp'] = groundtruth_df['st_time'].apply(lambda x: datetime.strptime(x.split('.')[0], '%Y-%m-%d %H:%M:%S').timestamp())
groundtruth_df = groundtruth_df.loc[:,['timestamp','anomaly_type','instance']]
groundtruth_df = groundtruth_df.rename(columns={'anomaly_type':'failure_type','instance':'cmdb_id'})
groundtruth_df['failure_type'] = groundtruth_df['failure_type'].apply(lambda x: x.replace('[','').replace(']',''))
ANOMALY_DICT = {
            "[memory_anomalies]": "memory",
            "[normal memory freed label]": "memory",
            "[access permission denied exception]": "access",
            "[login failure]": "login",
            "[file moving program]": "file",
        }
# groundtruth_df['level'] = groundtruth_df['failure_type'].apply(lambda x: ANOMALY_DICT[x])
# groundtruth_df['cmdb_id'] = groundtruth_df['cmdb_id'].apply(lambda x: x.rsplit("-", 2)[0])
groundtruth_df.to_csv(os.path.join(DATA_DIR, "gaia", "cases", "cases.csv"), index=False)
ad_cases = groundtruth_df['timestamp'].tolist()
ad_cases = sorted(ad_cases)
with open(os.path.join(DATA_DIR, "gaia", "cases", "ad_cases.pkl"), 'wb') as f:
    pickle.dump(ad_cases, f)
