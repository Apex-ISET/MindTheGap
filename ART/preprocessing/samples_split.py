import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ART_ROOT = os.path.dirname(_HERE)
DATA_DIR = os.path.join(ART_ROOT, "src", "data")
CLASSIFIED_DIR = os.environ.get("ART_CLASSIFIED_DIR", os.path.join(ART_ROOT, "classified_data"))
RAW_DIR = os.environ.get("ART_RAW_DIR", os.path.join(ART_ROOT, "raw_data"))

import bisect
import os
import pickle
from datetime import datetime

import pandas as pd


def find_files(path,keyword):
    __files = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.find(keyword) != -1 and file.endswith('.csv'):
                __files.append(os.path.join(root, file))
    return __files

groundtruth_dir = os.path.join(RAW_DIR, "RQ3", "tt_scene3_storage")
ex_gt_dir = os.path.join(CLASSIFIED_DIR, "tt_scene3_storage", "ts-seat-service")
groundtruth_files = find_files(groundtruth_dir, "groundtruth")
ex_gt_files = find_files(ex_gt_dir, "groundtruth")
# gt_dfs = pd.read_csv(groundtruth_dir)
gt_dfs = pd.concat([pd.read_csv(f) for f in groundtruth_files])
ex_gt_dfs = pd.concat([pd.read_csv(file) for file in ex_gt_files])

gt_dfs['timestamp'] = gt_dfs['st_time'].apply(lambda x: datetime.strptime(x, '%Y-%m-%d %H:%M:%S.%f').timestamp())
ex_gt_dfs['timestamp'] = ex_gt_dfs['st_time'].apply(lambda x: datetime.strptime(x, '%Y-%m-%d %H:%M:%S').timestamp())


gt_timestamp = gt_dfs["timestamp"].tolist()
ex_timestamp = ex_gt_dfs["timestamp"].tolist()

ex_timestamp = sorted(ex_timestamp)
result = []
for x in gt_timestamp:
    idx = bisect.bisect_left(ex_timestamp, x)
    left = max(idx-10,0)
    less = ex_timestamp[left:idx]
    right = min(idx+5,len(ex_timestamp))
    more = ex_timestamp[left:right]
    result.extend(less)
    result.extend(more)

result_set = set(result)
result = list(result_set)
test_timestamp = result
train_timestamp = [x for x in ex_timestamp if x not in result_set]
train_timestamp_set = set(train_timestamp)

with open(os.path.join(DATA_DIR, "tt", "samples", "samples.pkl"), 'rb') as f:
    samples = pickle.load(f)

train_samples = []
test_samples = []
samples = sorted(samples, key=lambda x:x[0])
for sample in samples:
    if sample[0] in result_set:
        test_samples.append(sample)
    else:
        train_samples.append(sample)

with open(os.path.join(DATA_DIR, "tt", "samples", "train_samples.pkl"), 'wb') as f:
    pickle.dump(train_samples, f)

with open(os.path.join(DATA_DIR, "tt", "samples", "test_samples.pkl"), 'wb') as f:
    pickle.dump(test_samples, f)

