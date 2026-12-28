import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ART_ROOT = os.path.dirname(os.path.dirname(_HERE))
DATA_DIR = os.path.join(ART_ROOT, "src", "data")
CLASSIFIED_DIR = os.environ.get("ART_CLASSIFIED_DIR", os.path.join(ART_ROOT, "classified_data"))
RAW_DIR = os.environ.get("ART_RAW_DIR", os.path.join(ART_ROOT, "raw_data"))

import pickle


ANOMALY_DICT = {
            "memory_anomalies": "memory",
            "normal memory freed label": "memory",
            "access permission denied exception": "access",
            "login failure": "login",
            "file moving program": "file",
}
services = ["logservice1", "logservice2", "mobservice1","mobservice2","redisservice1" ,"redisservice2", "dbservice1", "dbservice2" ,"webservice1" ,"webservice2"]
node_hash = {service:index for index, service in enumerate(services)}
anomalies = [a for a, b in ANOMALY_DICT.items()]
an_type = list(set([b for a, b in ANOMALY_DICT.items()]))
type_dict = {index : name for index, name in enumerate(an_type)} # 0:memory 1:access
type_reverse = {name:index for index,name in enumerate(an_type)} # memory:0 access:1
anomalies_dict = {anomaly: type_reverse[ANOMALY_DICT[anomaly]] for anomaly in anomalies}
channel_dict = ['docker_cpu_core_0_norm_pct', 'docker_cpu_core_0_pct', 'docker_cpu_core_0_ticks', 'docker_cpu_core_10_norm_pct', 'docker_cpu_core_10_pct', 'docker_cpu_core_10_ticks', 'docker_cpu_core_11_norm_pct', 'docker_cpu_core_11_pct', 'docker_cpu_core_11_ticks', 'docker_cpu_core_12_norm_pct', 'docker_cpu_core_12_pct', 'docker_cpu_core_12_ticks', 'docker_cpu_core_13_norm_pct', 'docker_cpu_core_13_pct', 'docker_cpu_core_13_ticks', 'docker_cpu_core_14_norm_pct', 'docker_cpu_core_14_pct', 'docker_cpu_core_14_ticks', 'docker_cpu_core_15_norm_pct', 'docker_cpu_core_15_pct', 'docker_cpu_core_15_ticks', 'docker_cpu_core_16_norm_pct', 'docker_cpu_core_16_pct', 'docker_cpu_core_16_ticks', 'docker_cpu_core_17_norm_pct', 'docker_cpu_core_17_pct', 'docker_cpu_core_17_ticks', 'docker_cpu_core_18_norm_pct', 'docker_cpu_core_18_pct', 'docker_cpu_core_18_ticks', 'docker_cpu_core_19_norm_pct', 'docker_cpu_core_19_pct', 'docker_cpu_core_19_ticks', 'docker_cpu_core_1_norm_pct', 'docker_cpu_core_1_pct', 'docker_cpu_core_1_ticks', 'docker_cpu_core_20_norm_pct', 'docker_cpu_core_20_pct', 'docker_cpu_core_20_ticks', 'docker_cpu_core_21_norm_pct', 'docker_cpu_core_21_pct', 'docker_cpu_core_21_ticks', 'docker_cpu_core_22_norm_pct', 'docker_cpu_core_22_pct', 'docker_cpu_core_22_ticks', 'docker_cpu_core_23_norm_pct', 'docker_cpu_core_23_pct', 'docker_cpu_core_23_ticks', 'docker_cpu_core_24_norm_pct', 'docker_cpu_core_24_pct', 'docker_cpu_core_24_ticks', 'docker_cpu_core_25_norm_pct', 'docker_cpu_core_25_pct', 'docker_cpu_core_25_ticks', 'docker_cpu_core_26_norm_pct', 'docker_cpu_core_26_pct', 'docker_cpu_core_26_ticks', 'docker_cpu_core_27_norm_pct', 'docker_cpu_core_27_pct', 'docker_cpu_core_27_ticks', 'docker_cpu_core_28_norm_pct', 'docker_cpu_core_28_pct', 'docker_cpu_core_28_ticks', 'docker_cpu_core_29_norm_pct', 'docker_cpu_core_29_pct', 'docker_cpu_core_29_ticks', 'docker_cpu_core_2_norm_pct', 'docker_cpu_core_2_pct', 'docker_cpu_core_2_ticks', 'docker_cpu_core_30_norm_pct', 'docker_cpu_core_30_pct', 'docker_cpu_core_30_ticks', 'docker_cpu_core_31_norm_pct', 'docker_cpu_core_31_pct', 'docker_cpu_core_31_ticks', 'docker_cpu_core_3_norm_pct', 'docker_cpu_core_3_pct', 'docker_cpu_core_3_ticks', 'docker_cpu_core_4_norm_pct', 'docker_cpu_core_4_pct', 'docker_cpu_core_4_ticks', 'docker_cpu_core_5_norm_pct', 'docker_cpu_core_5_pct', 'docker_cpu_core_5_ticks', 'docker_cpu_core_6_norm_pct', 'docker_cpu_core_6_pct', 'docker_cpu_core_6_ticks', 'docker_cpu_core_7_norm_pct', 'docker_cpu_core_7_pct', 'docker_cpu_core_7_ticks', 'docker_cpu_core_8_norm_pct', 'docker_cpu_core_8_pct', 'docker_cpu_core_8_ticks', 'docker_cpu_core_9_norm_pct', 'docker_cpu_core_9_pct', 'docker_cpu_core_9_ticks', 'docker_cpu_kernel_norm_pct', 'docker_cpu_kernel_pct', 'docker_cpu_kernel_ticks', 'docker_cpu_system_norm_pct', 'docker_cpu_system_pct', 'docker_cpu_system_ticks', 'docker_cpu_total_norm_pct', 'docker_cpu_total_pct', 'docker_cpu_user_norm_pct', 'docker_cpu_user_pct', 'docker_cpu_user_ticks', 'docker_diskio_read_bytes', 'docker_diskio_read_ops', 'docker_diskio_read_queued', 'docker_diskio_read_rate', 'docker_diskio_read_service_time', 'docker_diskio_read_wait_time', 'docker_diskio_reads', 'docker_diskio_summary_bytes', 'docker_diskio_summary_ops', 'docker_diskio_summary_queued', 'docker_diskio_summary_rate', 'docker_diskio_summary_service_time', 'docker_diskio_summary_wait_time', 'docker_diskio_total', 'docker_diskio_write_bytes', 'docker_diskio_write_ops', 'docker_diskio_write_queued', 'docker_diskio_write_rate', 'docker_diskio_write_service_time', 'docker_diskio_write_wait_time', 'docker_diskio_writes', 'docker_memory_fail_count', 'docker_memory_limit', 'docker_memory_rss_pct', 'docker_memory_rss_total', 'docker_memory_stats_active_anon', 'docker_memory_stats_active_file', 'docker_memory_stats_cache', 'docker_memory_stats_dirty', 'docker_memory_stats_hierarchical_memory_limit', 'docker_memory_stats_hierarchical_memsw_limit', 'docker_memory_stats_inactive_anon', 'docker_memory_stats_inactive_file', 'docker_memory_stats_mapped_file', 'docker_memory_stats_pgfault', 'docker_memory_stats_pgmajfault', 'docker_memory_stats_pgpgin', 'docker_memory_stats_pgpgout', 'docker_memory_stats_rss', 'docker_memory_stats_rss_huge', 'docker_memory_stats_total_active_anon', 'docker_memory_stats_total_active_file', 'docker_memory_stats_total_cache', 'docker_memory_stats_total_dirty', 'docker_memory_stats_total_inactive_anon', 'docker_memory_stats_total_inactive_file', 'docker_memory_stats_total_mapped_file', 'docker_memory_stats_total_pgfault', 'docker_memory_stats_total_pgmajfault', 'docker_memory_stats_total_pgpgin', 'docker_memory_stats_total_pgpgout', 'docker_memory_stats_total_rss', 'docker_memory_stats_total_rss_huge', 'docker_memory_stats_total_unevictable', 'docker_memory_stats_total_writeback', 'docker_memory_stats_unevictable', 'docker_memory_stats_writeback', 'docker_memory_usage_max', 'docker_memory_usage_pct', 'docker_memory_usage_total', 'docker_network_in_bytes', 'docker_network_in_dropped', 'docker_network_in_errors', 'docker_network_in_packets', 'docker_network_inbound_bytes', 'docker_network_inbound_dropped', 'docker_network_inbound_errors', 'docker_network_inbound_packets', 'docker_network_out_bytes', 'docker_network_out_dropped', 'docker_network_out_errors', 'docker_network_out_packets', 'docker_network_outbound_bytes', 'docker_network_outbound_dropped', 'docker_network_outbound_errors', 'docker_network_outbound_packets']


with open(os.path.join(DATA_DIR, "gaia", "hash_info", "channel_dict.pkl"), "wb") as f:
    pickle.dump(channel_dict, f)

with open(os.path.join(DATA_DIR, "gaia", "hash_info", "node_hash.pkl"), 'wb') as f:
    pickle.dump(node_hash, f)

with open(os.path.join(DATA_DIR, "gaia", "hash_info", "type_hash.pkl"), 'wb') as f:
    pickle.dump(anomalies_dict,f)

with open(os.path.join(DATA_DIR, "gaia", "hash_info", "type_dict.pkl"), 'wb') as f:
    pickle.dump(type_dict, f)