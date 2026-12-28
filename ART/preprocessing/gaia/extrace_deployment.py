import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ART_ROOT = os.path.dirname(os.path.dirname(_HERE))
DATA_DIR = os.path.join(ART_ROOT, "src", "data")
CLASSIFIED_DIR = os.environ.get("ART_CLASSIFIED_DIR", os.path.join(ART_ROOT, "classified_data"))
RAW_DIR = os.environ.get("ART_RAW_DIR", os.path.join(ART_ROOT, "raw_data"))

import os

import pandas as pd

def find_files(path, keyword):
    res = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.find(keyword) != -1 and file.endswith(".csv"):
                res.append(os.path.join(root, file))
    return res

trace_files = find_files(os.path.join(RAW_DIR, "new_GAIA"), "trace")
trace_df = pd.concat([pd.read_csv(trace_path) for trace_path in trace_files])

services = ['webservice1', 'logservice2', 'redisservice2', 'dbservice2', 'redisservice1', 'logservice1', 'dbservice1', 'mobservice2', 'mobservice1', 'webservice2']

dt = trace_df.set_index("span_id")['service_name'].to_dict()

trace_df['caller_name'] = trace_df['parent_id'].apply(lambda x: dt[x] if x in dt else 'None')

trace_df = trace_df[(trace_df['caller_name'].isin(services)) & (trace_df['service_name'].isin(services))]

calls_df = trace_df[['timestamp','caller_name','service_name']]
calls_df.to_csv(os.path.join(CLASSIFIED_DIR, "gaia", "calls.csv"), index=False)