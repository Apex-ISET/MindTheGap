import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ART_ROOT = os.path.dirname(_HERE)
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

trace_files = find_files(os.path.join(RAW_DIR, "RQ3", "tt_scene3_storage"), "trace")
trace_dfs = []
for trace_file in trace_files:
    print(trace_file)
    trace_dfs.append(pd.read_csv(trace_file))
trace_df = pd.concat(trace_dfs)
# trace_df = pd.concat([pd.read_csv(trace_path) for trace_path in trace_files])

services = ['ts-admin-order-service', 'ts-verification-code-service', 'ts-seat-service', 'ts-rebook-service', 'ts-config-service', 'ts-delivery-service', 'ts-preserve-other-service', 'ts-admin-user-service', 'ts-travel-plan-service', 'ts-notification-service', 'ts-price-service', 'ts-order-other-service', 'ts-auth-service', 'ts-travel2-service', 'ts-assurance-service', 'ts-food-delivery-service', 'ts-execute-service', 'ts-train-food-service', 'ts-ticket-office-service', 'ts-admin-travel-service', 'ts-avatar-service', 'ts-preserve-service', 'ts-route-plan-service', 'ts-news-service', 'ts-user-service', 'ts-voucher-service', 'ts-admin-basic-info-service', 'ts-admin-route-service', 'ts-gateway-service', 'ts-consign-service', 'ts-security-service', 'ts-station-food-service', 'ts-wait-order-service', 'ts-consign-price-service', 'ts-ui-dashboard', 'ts-contacts-service', 'ts-route-service', 'ts-order-service', 'ts-payment-service', 'ts-station-service', 'ts-travel-service', 'ts-train-service', 'ts-food-service', 'ts-cancel-service', 'ts-inside-payment-service', 'ts-basic-service']

dt = trace_df.set_index("span_id")['service_name'].to_dict()

trace_df['caller_name'] = trace_df['parent_id'].apply(lambda x: dt[x] if x in dt else 'None')

trace_df = trace_df[(trace_df['caller_name'].isin(services)) & (trace_df['service_name'].isin(services))]

calls_df = trace_df[['timestamp','caller_name','service_name']]
calls_df.to_csv(os.path.join(CLASSIFIED_DIR, "tt_scene3_storage", "calls.csv"), index=False)