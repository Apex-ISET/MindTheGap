import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ART_ROOT = os.path.dirname(_HERE)
DATA_DIR = os.path.join(ART_ROOT, "src", "data")
CLASSIFIED_DIR = os.environ.get("ART_CLASSIFIED_DIR", os.path.join(ART_ROOT, "classified_data"))
RAW_DIR = os.environ.get("ART_RAW_DIR", os.path.join(ART_ROOT, "raw_data"))

import pickle


ANOMALY_DICT = {
    'network_delay': 'network',
    'return': 'return',
    'exception': 'exception',
    'cpu_contention': 'cpu',
        }
services = ['ts-admin-order-service', 'ts-verification-code-service', 'ts-seat-service', 'ts-rebook-service', 'ts-config-service', 'ts-delivery-service', 'ts-preserve-other-service', 'ts-admin-user-service', 'ts-travel-plan-service', 'ts-notification-service', 'ts-price-service', 'ts-order-other-service', 'ts-auth-service', 'ts-travel2-service', 'ts-assurance-service', 'ts-food-delivery-service', 'ts-execute-service', 'ts-train-food-service', 'ts-ticket-office-service', 'ts-admin-travel-service', 'ts-avatar-service', 'ts-preserve-service', 'ts-route-plan-service', 'ts-news-service', 'ts-ui-dashboard-5477b965f-2chkr', 'ts-user-service', 'ts-voucher-service', 'ts-admin-basic-info-service', 'ts-admin-route-service', 'ts-ui-dashboard-5477b965f-lwprp', 'ts-gateway-service', 'ts-consign-service', 'ts-security-service', 'ts-station-food-service', 'ts-wait-order-service', 'ts-consign-price-service', 'ts-contacts-service', 'ts-route-service', 'ts-order-service', 'ts-payment-service', 'ts-station-service', 'ts-travel-service', 'ts-train-service', 'ts-food-service', 'ts-cancel-service', 'ts-inside-payment-service', 'ts-basic-service']



node_hash = {service:index for index, service in enumerate(services)}
anomalies = [a for a, b in ANOMALY_DICT.items()]
an_type = list(set([b for a, b in ANOMALY_DICT.items()]))
type_dict = {index : name for index, name in enumerate(an_type)} # 0:memory 1:access
type_reverse = {name:index for index,name in enumerate(an_type)} # memory:0 access:1
anomalies_dict = {anomaly: type_reverse[ANOMALY_DICT[anomaly]] for anomaly in anomalies}
channel_dict = ['pod_network_receive_bytes', 'pod_cpu_usage_rate_percent', 'node_memory_usage_rate_percent', 'pod_server_latency_p99_s', 'pod_workload_ops', 'pod_client_latency_p90_s', 'pod_success_rate_percent', 'pod_network_transmit_bytes', 'pod_memory_usage_mi', 'pod_client_latency_p95_s', 'node_cpu_usage_rate_percent', 'pod_client_latency_p99_s', 'node_network_receive_bytes', 'pod_syscall_write', 'pod_syscall_read', 'pod_server_latency_p90_s', 'pod_cpu_usage_m', 'pod_memory_usage_rate_percent', 'pod_server_latency_p95_s']




with open(os.path.join(DATA_DIR, "tt", "hash_info", "channel_dict.pkl"), "wb") as f:
    pickle.dump(channel_dict, f)

with open(os.path.join(DATA_DIR, "tt", "hash_info", "node_hash.pkl"), 'wb') as f:
    pickle.dump(node_hash, f)

with open(os.path.join(DATA_DIR, "tt", "hash_info", "type_hash.pkl"), 'wb') as f:
    pickle.dump(anomalies_dict,f)

with open(os.path.join(DATA_DIR, "tt", "hash_info", "type_dict.pkl"), 'wb') as f:
    pickle.dump(type_dict, f)