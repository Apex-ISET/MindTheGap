import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ART_ROOT = os.path.dirname(_HERE)
DATA_DIR = os.path.join(ART_ROOT, "src", "data")
CLASSIFIED_DIR = os.environ.get("ART_CLASSIFIED_DIR", os.path.join(ART_ROOT, "classified_data"))
RAW_DIR = os.environ.get("ART_RAW_DIR", os.path.join(ART_ROOT, "raw_data"))

import os
import pickle
from datetime import datetime

from tqdm import tqdm
import numpy as np
import torch
from typing import List
import pandas as pd
import dgl


def data_process(data:str):
    # print(data)
    data = data.replace("nan", "0")
    try:
        data = eval(data)
    except:
        data = np.fromstring(data.strip('[]'), sep=' ')
        return data.tolist()
    return data

def build_sample(timestamp, nodes_num, features, src, dst):
    graph = dgl.graph((src, dst), num_nodes=nodes_num)
    return timestamp, dgl.add_self_loop(graph), torch.tensor(features,dtype=torch.float32)

def find_files(base_path,key_word:str):
    src_files = []
    for root, dirs, files in os.walk(base_path):
        for file in files:
            if file.endswith(".csv") and file.find(key_word) != -1:
                src_files.append(os.path.join(root, file))
    # print(src_files)
    return src_files

instances_num = 46
dataset_path = os.path.join(CLASSIFIED_DIR, "tt_scene3_storage")
services = ['ts-admin-order-service', 'ts-verification-code-service', 'ts-seat-service', 'ts-rebook-service', 'ts-config-service', 'ts-delivery-service', 'ts-preserve-other-service', 'ts-admin-user-service', 'ts-travel-plan-service', 'ts-notification-service', 'ts-price-service', 'ts-order-other-service', 'ts-auth-service', 'ts-travel2-service', 'ts-assurance-service', 'ts-food-delivery-service', 'ts-execute-service', 'ts-train-food-service', 'ts-ticket-office-service', 'ts-admin-travel-service', 'ts-avatar-service', 'ts-preserve-service', 'ts-route-plan-service', 'ts-news-service', 'ts-user-service', 'ts-voucher-service', 'ts-admin-basic-info-service', 'ts-admin-route-service', 'ts-gateway-service', 'ts-consign-service', 'ts-security-service', 'ts-station-food-service', 'ts-wait-order-service', 'ts-consign-price-service', 'ts-ui-dashboard', 'ts-contacts-service', 'ts-route-service', 'ts-order-service', 'ts-payment-service', 'ts-station-service', 'ts-travel-service', 'ts-train-service', 'ts-food-service', 'ts-cancel-service', 'ts-inside-payment-service', 'ts-basic-service']
services_dict = {service : idx for idx, service in enumerate(services)}
log_data = []
trace_data = []
metric_data = []

for idx, service in enumerate(services):
    path = os.path.join(dataset_path, service)
    log_file = find_files(path, 'LOG_DATA')[0]
    log_df = pd.read_csv(log_file)
    log_df = log_df.drop_duplicates(subset=['timestamp'], keep='first')
    log_df = log_df.set_index('timestamp')
    log_data.append(log_df)

    trace_file = find_files(path, 'TRACE_DATA')[0]
    # print(trace_file)
    trace_df = pd.read_csv(trace_file)
    trace_df = trace_df.drop_duplicates(subset=['timestamp'], keep='first')
    trace_df = trace_df.set_index('timestamp')
    trace_data.append(trace_df)

    metric_file = find_files(path, 'METRIC_DATA')[0]
    # print(metric_file)
    metric_df = pd.read_csv(metric_file)
    metric_df = metric_df.drop_duplicates(subset=['timestamp'], keep='first')
    metric_df = metric_df.set_index('timestamp')
    metric_data.append(metric_df)

# print(log_data)
# print(trace_data)
# print(metric_data)

gt_path = os.path.join(CLASSIFIED_DIR, "tt_scene3_storage", "ts-seat-service")
gt_files = find_files(gt_path, 'groundtruth')
gt_df = pd.concat([pd.read_csv(file) for file in gt_files])
# gt_df = gt_df.drop_duplicates(subset=['timestamp'], keep='first')

calls_df = pd.read_csv(os.path.join(CLASSIFIED_DIR, "tt_scene3_storage", "calls.csv"))

samples = []
bar = tqdm(total=len(gt_df))
for index, row in gt_df.iterrows():
    date = row["st_time"]
    timestamp = datetime.strptime(date, '%Y-%m-%d %H:%M:%S').timestamp()

    calls = calls_df.query(f"timestamp >= {timestamp} & timestamp <= {timestamp+60}")
    called = []
    caller = []
    call_set = set()
    for idx, call in calls.iterrows():
        _caller = services_dict[call["caller_name"]]
        _called = services_dict[call["service_name"]]
        if (_called,_caller) in call_set:
            continue
        call_set.add((_called,_caller))
        called.append(_called)
        caller.append(_caller)

    data = []
    for idx, service in enumerate(services):
        # print(service)
        m_data = data_process(metric_data[idx].loc[timestamp]['value'])
        t_data = data_process(trace_data[idx].loc[timestamp]['value'])
        l_data = data_process(log_data[idx].loc[timestamp]['value'])

        # m_data = metric_data[idx].loc[timestamp]['value']
        # t_data = trace_data[idx].loc[timestamp]['value']
        # l_data = log_data[idx].loc[timestamp]['value']

        # print(service)
        # print(type(m_data), type(t_data), type(l_data))
        # print(m_data)
        # instance_data = eval(m_data) + eval(t_data) + eval(l_data)
        instance_data = m_data + t_data + l_data
        # instance_data = m_data + t_data
        # print(len(m_data), len(t_data), len(l_data))
        # print(type(instance_data))
        data.append(instance_data)
        # print(data)
    sample = build_sample(timestamp, instances_num, data, caller, called)
    samples.append(sample)
    bar.update(1)
bar.close()

save_path = os.path.join(DATA_DIR, "tt", "samples")
with open(os.path.join(save_path, 'samples.pkl'), 'wb') as f:
   pickle.dump(samples, f)



