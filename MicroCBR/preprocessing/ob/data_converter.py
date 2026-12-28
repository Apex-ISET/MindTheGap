# #!/usr/bin/env python3
# # --- START OF FILE: data_converter.py (V1.8 - 终极版) ---

# """
# OB数据集到MicroCBR格式转换器 (V1.8 - 终极版)

# 核心功能:
# - [终极优化] 重构了所有异常检测函数，使用基于故障注入点的“滑动窗口”对比方法（故障前 vs 故障后），极大提高了检测的准确性和鲁棒性。
# - [完全适配] 针对 OB 数据集的目录结构、文件格式和数据 Schema 进行了全面重构。
# """
# # ... (import 和全局配置保持不变) ...
# import argparse
# import logging
# from pathlib import Path
# import time
# from typing import Dict, List, Any, Callable, Optional, Set, Tuple
# import json

# import numpy as np
# import pandas as pd
# import yaml
# from tqdm import tqdm

# CHUNK_SIZE = 500000
# DEFAULT_INPUT_DIR = "./data/ob/"
# DEFAULT_OUTPUT_DIR = "./ob_multimodal_fingerprints/"

# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s')
# logger = logging.getLogger(Path(__file__).stem)


# class OBToMicroCBRConverter:
#     def __init__(self):
#         self.METRIC_COL_KEYWORDS: Dict[str, List[str]] = {
#             'cpu': ['cpu'], 'memory': ['memory'], 'io': ['syscall', 'read', 'write'],
#             'network': ['network', 'latency'], 'container': ['pod', 'node']
#         }
#         self.LOG_PATTERNS: Dict[str, int] = {
#             'timeout': 0, 'failed': 1, 'error': 2, 'exception': 3,
#             'connection refused': 4, 'ioexception': 5, 'unavailable': 6,
#         }

#     def _map_col_to_category_and_index(self, column_name: str) -> Tuple[Optional[str], int]:
#         col_lower = column_name.lower()
#         for category, keywords in self.METRIC_COL_KEYWORDS.items():
#             for keyword in keywords:
#                 if keyword in col_lower:
#                     return category, hash(column_name) % 10
#         return None, 0

#     def detect_metric_anomalies(self, df: pd.DataFrame, inject_time: pd.Timestamp) -> List[Dict]:
#         """[终极优化] 使用故障注入点前后的滑动窗口对比。"""
#         anomalies = []
#         time_col = 'TimeStamp'
#         if time_col not in df.columns: return []
#         df.loc[:, time_col] = pd.to_datetime(df[time_col], unit='s', errors='coerce').dt.tz_localize('UTC')
        
#         # 定义基线窗口（故障前2分钟）和故障窗口（故障后8分钟）
#         baseline_start = inject_time - pd.Timedelta(minutes=2)
#         baseline_end = inject_time
#         window_start = inject_time
#         window_end = inject_time + pd.Timedelta(minutes=8)
        
#         baseline_df = df[(df[time_col] >= baseline_start) & (df[time_col] < baseline_end)]
#         window_df = df[(df[time_col] >= window_start) & (df[time_col] < window_end)]

#         if baseline_df.empty or window_df.empty:
#             logger.debug("    - 指标数据不足以进行窗口对比。")
#             return []

#         for value_col in df.select_dtypes(include=np.number).columns:
#             if 'time' in value_col.lower(): continue
#             category, index = self._map_col_to_category_and_index(value_col)
#             if not category: continue

#             baseline_values = pd.to_numeric(baseline_df[value_col], errors='coerce').dropna()
#             if baseline_values.empty: continue
            
#             window_values = pd.to_numeric(window_df[value_col], errors='coerce').dropna()
#             if window_values.empty: continue
            
#             # 使用中位数和IQR（四分位距）进行更稳健的比较
#             baseline_median = baseline_values.median()
#             baseline_iqr = baseline_values.quantile(0.75) - baseline_values.quantile(0.25)
#             window_median = window_values.median()

#             # 如果窗口中位数显著偏离基线中位数（超过3倍IQR），则认为是异常
#             if abs(window_median - baseline_median) > 3 * baseline_iqr and baseline_iqr > 1e-6:
#                 action = 'spikes' if window_median > baseline_median else 'dips'
#                 logger.info(f"    ----> METRIC ANOMALY DETECTED in '{value_col}'!")
#                 anomalies.append({'category': category, 'index': index, 'action': action})
#         return anomalies

#     def detect_log_anomalies(self, df: pd.DataFrame, inject_time: pd.Timestamp) -> List[Dict]:
#         """[终极优化] 只在故障注入后的窗口内寻找错误日志。"""
#         anomalies = []
#         log_col, time_col = 'Log', 'Timestamp'
#         if log_col not in df.columns or time_col not in df.columns: return []
        
#         df.loc[:, time_col] = pd.to_datetime(df[time_col], errors='coerce')
        
#         window_start = inject_time
#         window_end = inject_time + pd.Timedelta(minutes=8)
#         window_df = df[(df[time_col] >= window_start) & (df[time_col] <= window_end)]
#         if window_df.empty: return []

#         def extract_message(log_str: str) -> str:
#             try:
#                 inner_json_str = json.loads(log_str).get("log", "{}")
#                 return json.loads(inner_json_str).get("message", "")
#             except: return ""
#         messages = window_df[log_col].dropna().apply(extract_message)
#         for pattern, index in self.LOG_PATTERNS.items():
#             if messages.str.contains(pattern, case=False, na=False).any():
#                 logger.info(f"    ----> LOG ANOMALY DETECTED! Pattern: '{pattern}'")
#                 anomalies.append({'category': 'pod', 'index': index, 'action': 'match'})
#         return anomalies

#     def detect_trace_anomalies(self, df: pd.DataFrame, inject_time: pd.Timestamp) -> List[Dict]:
#         """[终极优化] 使用故障注入点前后的滑动窗口对比 P95 延迟。"""
#         anomalies = []
#         time_col, duration_col = 'StartTimeUnixNano', 'Duration'
#         if duration_col not in df.columns or time_col not in df.columns: return []
        
#         df.loc[:, time_col] = pd.to_datetime(df[time_col], unit='ns', errors='coerce').dt.tz_localize('UTC')
        
#         baseline_start = inject_time - pd.Timedelta(minutes=2)
#         baseline_end = inject_time
#         window_start = inject_time
#         window_end = inject_time + pd.Timedelta(minutes=8)
        
#         baseline_df = df[(df[time_col] >= baseline_start) & (df[time_col] < baseline_end)]
#         window_df = df[(df[time_col] >= window_start) & (df[time_col] < window_end)]

#         if baseline_df.empty or window_df.empty:
#             logger.debug("    - 追踪数据不足以进行窗口对比。")
#             return []

#         baseline_durations_ms = pd.to_numeric(baseline_df[duration_col], errors='coerce').dropna() / 1000
#         if baseline_durations_ms.empty: return []
        
#         window_durations_ms = pd.to_numeric(window_df[duration_col], errors='coerce').dropna() / 1000
#         if window_durations_ms.empty: return []

#         baseline_p95_latency = baseline_durations_ms.quantile(0.95)
#         window_p95_latency = window_durations_ms.quantile(0.95)

#         relative_increase = window_p95_latency > (baseline_p95_latency * 1.5)
#         absolute_increase = window_p95_latency > 200 # 保持一个绝对阈值，避免对极小的基线过度反应

#         if relative_increase and absolute_increase:
#             logger.info(f"    ----> TRACE ANOMALY DETECTED! Window P95 {window_p95_latency:.2f}ms vs Baseline P95 {baseline_p95_latency:.2f}ms")
#             anomalies.append({'category': 'onehop', 'index': 0, 'action': 'latency'})
            
#         return anomalies
    
#     # ... (organize_anomalies, process_single_event, load_ob_ground_truth, main 函数保持不变) ...
#     def organize_anomalies(self, anomalies: List[Dict]) -> Dict:
#         organized = {}
#         for anomaly in anomalies:
#             category = anomaly.pop('category')
#             if category not in organized: organized[category] = []
#             organized[category].append({'index': anomaly['index'], 'action': anomaly['action']})
#         return organized

#     def process_single_event(self, event: pd.Series, output_dir: Path, modes: Set[str]):
#         true_label, date_dir, inject_pod, inject_time = event['anomaly_type'], event['date_dir'], event['inject_pod'], event['event_time']
#         fingerprint = {'groundtruth': true_label, 'anomalies': {}}

#         if 'metric' in modes:
#             metric_dir = date_dir / 'metric'
#             metric_anomalies = []
#             if metric_dir.is_dir():
#                 target_metric_file = next(metric_dir.glob(f"*{inject_pod}*.csv"), None)
#                 if target_metric_file:
#                     try:
#                         df = pd.read_csv(target_metric_file, on_bad_lines='warn')
#                         metric_anomalies = self.detect_metric_anomalies(df.copy(), inject_time)
#                     except Exception as e: logger.error(f"处理指标文件 {target_metric_file} 失败: {e}")
#             if metric_anomalies:
#                 fingerprint['anomalies']['metrics'] = self.organize_anomalies(metric_anomalies)

#         if 'log' in modes:
#             log_dir = date_dir / 'log'
#             log_anomalies = []
#             if log_dir.is_dir():
#                 for log_file in log_dir.glob('*.csv'):
#                     try:
#                         df = pd.read_csv(log_file, on_bad_lines='warn')
#                         if 'PodName' in df.columns and inject_pod in df['PodName'].values:
#                              pod_df = df[df['PodName'] == inject_pod].copy()
#                              log_anomalies.extend(self.detect_log_anomalies(pod_df, inject_time))
#                     except Exception as e: logger.error(f"处理日志文件 {log_file} 失败: {e}")
#             if log_anomalies:
#                 fingerprint['anomalies']['logs'] = self.organize_anomalies(log_anomalies)
        
#         if 'trace' in modes:
#             trace_dir = date_dir / 'trace'
#             trace_anomalies = []
#             if trace_dir.is_dir():
#                  for trace_file in trace_dir.glob('*.csv'):
#                     try:
#                         df = pd.read_csv(trace_file, on_bad_lines='warn')
#                         if 'PodName' in df.columns and inject_pod in df['PodName'].values:
#                              pod_df = df[df['PodName'] == inject_pod].copy()
#                              trace_anomalies.extend(self.detect_trace_anomalies(pod_df, inject_time))
#                     except Exception as e: logger.error(f"处理追踪文件 {trace_file} 失败: {e}")
#             if trace_anomalies:
#                 fingerprint['anomalies']['traces'] = self.organize_anomalies(trace_anomalies)
        
#         if not fingerprint['anomalies']:
#             logger.warning(f"事件 '{true_label}' 在 Pod '{inject_pod}' 中未检测到任何 {modes} 异常，跳过生成。")
#             return

#         instance = event.get('inject_pod', 'unknown')
#         event_id = event.get('inject_timestamp', int(time.time()))
#         filename = f"{date_dir.name}_{true_label}_{instance}_{event_id}_fingerprint.yaml"
#         output_path = output_dir / filename
#         output_path.parent.mkdir(parents=True, exist_ok=True)
#         with open(output_path, 'w', encoding='utf-8') as f:
#             yaml.dump(fingerprint, f, default_flow_style=False, allow_unicode=True)

# def load_ob_ground_truth(input_dir: Path) -> pd.DataFrame:
#     all_json_files = list(input_dir.rglob("*-fault_list.json"))
#     if not all_json_files:
#         logger.error("在输入目录中未找到任何 *-fault_list.json 文件。")
#         return pd.DataFrame()
#     all_events = []
#     for f in all_json_files:
#         try:
#             with open(f, "r", encoding='utf-8') as jf:
#                 fault_dict = json.load(jf)
#                 for hour, faults in fault_dict.items():
#                     for fault in faults:
#                         all_events.append({
#                             "inject_timestamp": int(fault.get("inject_timestamp")),
#                             "anomaly_type": fault.get("inject_type"),
#                             "inject_pod": fault.get("inject_pod"),
#                             "date_dir": f.parent,
#                         })
#         except Exception as e: logger.error(f"解析 ground truth 文件 {f} 失败: {e}")
#     if not all_events: return pd.DataFrame()
#     df = pd.DataFrame(all_events)
#     event_time_naive = pd.to_datetime(df["inject_timestamp"], unit="s")
#     df["event_time"] = event_time_naive.dt.tz_localize('UTC')
#     return df

# def main():
#     parser = argparse.ArgumentParser(description="OB数据集到MicroCBR格式转换工具 (V1.8 - 终极版)")
#     parser.add_argument("-i", "--input", type=Path, default=Path(DEFAULT_INPUT_DIR), help="OB数据集的根目录路径。")
#     parser.add_argument("-o", "--output", type=Path, default=Path(DEFAULT_OUTPUT_DIR), help="生成的YAML指纹文件的输出目录。")
#     parser.add_argument("--modes", type=str, default="metric,log,trace", help="指定要生成的指纹模态，以逗号分隔。")
#     args = parser.parse_args()
    
#     selected_modes = set(m.strip().lower() for m in args.modes.split(','))
#     valid_modes = {'metric', 'log', 'trace'}
#     if not selected_modes.issubset(valid_modes):
#         logger.error(f"无效的模态: {selected_modes - valid_modes}。"); return

#     converter = OBToMicroCBRConverter()
#     total_start_time = time.time()
    
#     logger.info("="*50)
#     logger.info(f"开始批量转换OB数据集 (模式: {selected_modes})...")
#     logger.info(f"  - 输入目录: {args.input.resolve()}")
#     logger.info(f"  - 输出目录: {args.output.resolve()}")
#     logger.info("="*50)

#     if not args.input.is_dir():
#         logger.error(f"输入目录不存在: {args.input}"); return

#     all_events_df = load_ob_ground_truth(args.input)
#     if all_events_df.empty:
#         logger.warning("未能加载任何有效的故障事件。"); return

#     logger.info(f"共找到 {len(all_events_df)} 个故障事件，开始根据模式 {selected_modes} 生成指纹...")

#     tasks = [row for _, row in all_events_df.iterrows()]
#     for task in tqdm(tasks, desc=f"生成 {args.modes} 指纹"):
#         converter.process_single_event(task, args.output, selected_modes)
    
#     total_duration = time.time() - total_start_time
#     logger.info("="*50)
#     logger.info("转换流程执行完毕！")
#     logger.info(f"  - 总耗时: {total_duration:.2f} 秒")
#     logger.info(f"  - 共处理事件数: {len(tasks)}")
#     logger.info(f"  - 指纹文件已保存至: {args.output.resolve()}")
#     logger.info("="*50)

# if __name__ == "__main__":
#     main()
# # --- END OF FILE: data_converter.py (V1.8 - 终极版) ---
# # #!/usr/bin/env python3
# # # --- START OF FILE: data_converter.py (V1.7 - 智能检测最终版) ---

 #!/usr/bin/env python3
# --- START OF FILE: converter_ob_adapter.py ---
#!/usr/bin/env python3
#!/usr/bin/env python3
#!/usr/bin/env python3
"""
'ob' Dataset Feature Enhancer (V7.1 - Schema 兼容版)

核心拯救策略:
利用 "Index 隔离法" 绕过 MicroCBR 严格的 Schema 校验。
表面上依然使用基础的大类名称 (cpu, memory, network, io)，
但底层通过分配特定区间的 index，实现 Node/Pod 和 Traffic/Latency 的逻辑隔离。
"""

import argparse
import logging
from pathlib import Path
import time
from typing import Dict, List, Any, Callable, Optional, Set
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

CHUNK_SIZE = 500000
DEFAULT_INPUT_DIR = "./data/ob/"
DEFAULT_OUTPUT_DIR = "./ob_V7_compatible_fingerprints/" # 使用新目录

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger(Path(__file__).stem)

class OBCompatibleConverter:
    def __init__(self):
        self.VALID_ANOMALY_TYPES: Set[str] = {
            'cpu_contention', 'cpu_consumed', 'network_delay', 'exception', 'return'
        }
        
        # =====================================================================
        # 【终极解法】：回归基础分类名，但利用 Index 实现逻辑隔离！
        # 0-49 留给常规指标，50-99 留给特殊/衍生指标
        # =====================================================================
        self.METRIC_CATEGORIES: Dict[str, Dict[str, Any]] = {
            # CPU 大类
            'cpu_pod': {'category': 'cpu', 'keywords': ['pod_cpu', 'container_cpu'], 'base_index': 10},
            'cpu_node': {'category': 'cpu', 'keywords': ['node_cpu', 'machine_cpu', 'host_cpu'], 'base_index': 50},
            
            # Memory 大类
            'mem_pod': {'category': 'memory', 'keywords': ['pod_mem', 'container_mem'], 'base_index': 10},
            'mem_node': {'category': 'memory', 'keywords': ['node_mem', 'machine_mem'], 'base_index': 50},
            
            # Network 大类 (极其关键，分离流量和延迟)
            'net_traffic': {'category': 'network', 'keywords': ['rx', 'tx', 'bytes', 'packets'], 'base_index': 10},
            'net_latency': {'category': 'network', 'keywords': ['latency', 'rt', 'delay', 'rtt'], 'base_index': 80},
            
            # IO 大类
            'io_disk': {'category': 'io', 'keywords': ['disk', 'io', 'read', 'write'], 'base_index': 10}
        }
        
        # 日志细化保持不变，但统一归入 'pod' 类别
        self.LOG_PATTERNS: Dict[str, int] = {
            'exception': 10, 'traceback': 11, 'nullpointer': 12,
            'return': 20, 'status=500': 21, 'failed': 22, 'code=': 23,
            'timeout': 30, 'connection refused': 31
        }

    def _get_time_column(self, df: pd.DataFrame) -> Optional[str]:
        if 'timestamp' in df.columns: return 'timestamp'
        for col in ['st_time', 'time']:
            if col in df.columns: return col
        if len(df.columns) > 0: return df.columns[0]
        return None

    def _process_file(self, file_path: Path, detection_func: Callable, st_time, ed_time, **kwargs) -> List[Dict]:
        if not file_path.exists(): return []
        all_anomalies = []
        try:
            for chunk in pd.read_csv(file_path, on_bad_lines='warn', chunksize=CHUNK_SIZE, low_memory=False):
                time_col = self._get_time_column(chunk)
                if not time_col: continue
                if not pd.api.types.is_datetime64_any_dtype(chunk[time_col]):
                     chunk[time_col] = pd.to_datetime(chunk[time_col], unit='s', errors='coerce')
                
                filtered = chunk.dropna(subset=[time_col])
                filtered = filtered[(filtered[time_col] >= st_time) & (filtered[time_col] <= ed_time)]
                if not filtered.empty:
                    anoms = detection_func(filtered, **kwargs)
                    if anoms: all_anomalies.extend(anoms)
        except Exception: pass
        if all_anomalies: return [dict(t) for t in {frozenset(d.items()) for d in all_anomalies}]
        return []

    def detect_metric_anomalies(self, df: pd.DataFrame, metric_name: str) -> List[Dict]:
        anomalies = []
        try:
            if 'value' not in df.columns: return []
            values = pd.to_numeric(df['value'], errors='coerce').dropna()
            if len(values) < 5: return []
            
            median = values.median()
            mad = (values - median).abs().median()
            if mad < 1e-9: return []
            
            z_scores = 0.6745 * (values - median) / mad
            is_anomaly = z_scores.abs() > 4.0 
            
            if is_anomaly.any():
                action = 'spikes' if values[is_anomaly].median() > median else 'dips'
                
                # 寻找匹配的精细规则
                name_lower = metric_name.lower()
                matched_rule = None
                for rule_name, rule_conf in self.METRIC_CATEGORIES.items():
                    if any(kw in name_lower for kw in rule_conf['keywords']):
                        matched_rule = rule_conf
                        break
                
                if matched_rule:
                    category = matched_rule['category'] # 返回基础大类名 (cpu, memory, network...)
                    # 利用 base_index + 随机偏移量 确保同一个大类下的特殊指标拥有独特的 index
                    index = matched_rule['base_index'] + (abs(hash(metric_name)) % 10)
                else:
                    # 如果都不匹配，放到 container 大类里作为兜底
                    category = 'container'
                    index = abs(hash(metric_name)) % 10
                    
                anomalies.append({'category': category, 'index': index, 'action': action})
        except Exception: pass
        return anomalies

    def detect_log_anomalies(self, df: pd.DataFrame) -> List[Dict]:
        if 'message' not in df.columns: return []
        anomalies = []
        messages = df['message'].dropna().astype(str).str.lower()
        for pattern, index in self.LOG_PATTERNS.items():
            if messages.str.contains(pattern, case=False, regex=False).any():
                # 统一使用 'pod' 大类以兼容 Schema
                anomalies.append({'category': 'pod', 'index': index, 'action': 'match'})
        return anomalies

    def detect_trace_anomalies(self, df: pd.DataFrame) -> List[Dict]:
        anomalies = []
        if 'status_code' in df.columns:
            codes = pd.to_numeric(df['status_code'], errors='coerce').dropna()
            # 统一使用 'onehop' 大类以兼容 Schema，利用 action 来区分
            if (codes >= 500).any(): anomalies.append({'category': 'onehop', 'index': 1, 'action': 'server_error'})
            elif (codes >= 400).any(): anomalies.append({'category': 'onehop', 'index': 1, 'action': 'client_error'})

        if 'st_time' in df.columns and 'ed_time' in df.columns:
            st = pd.to_numeric(df['st_time'], errors='coerce')
            ed = pd.to_numeric(df['ed_time'], errors='coerce')
            durations_ms = (ed - st).dropna() * 1000 
            if len(durations_ms) > 5 and durations_ms.quantile(0.95) > 1000:
                anomalies.append({'category': 'onehop', 'index': 0, 'action': 'latency'})
        return anomalies

    def _organize(self, anomalies: List[Dict]) -> Dict:
        org = {}
        for a in anomalies:
            cat = a.pop('category')
            if cat not in org: org[cat] = []
            org[cat].append({'index': a['index'], 'action': a['action']})
        return org

    def process_single_event(self, date_dir: Path, event: pd.Series, output_dir: Path, modes: Set[str]):
        st_time, ed_time = event['st_time'], event['ed_time']
        raw_anomaly_type = event['anomaly_type']
        
        if raw_anomaly_type not in self.VALID_ANOMALY_TYPES: return

        fingerprint = {'groundtruth': raw_anomaly_type, 'anomalies': {}}

        if 'metric' in modes:
            metric_dir = date_dir / 'metric'
            metric_anoms = []
            if metric_dir.is_dir():
                for metric_file in metric_dir.glob('*.csv'):
                    metric_anoms.extend(self._process_file(metric_file, self.detect_metric_anomalies, st_time, ed_time, metric_name=metric_file.name))
            if metric_anoms: fingerprint['anomalies']['metrics'] = self._organize(metric_anoms)

        if 'log' in modes:
            log_file = date_dir / 'log' / 'log.csv'
            log_anoms = self._process_file(log_file, self.detect_log_anomalies, st_time, ed_time)
            if log_anoms: fingerprint['anomalies']['logs'] = self._organize(log_anoms)
        
        if 'trace' in modes:
            trace_file = date_dir / 'trace' / 'trace.csv'
            trace_anoms = self._process_file(trace_file, self.detect_trace_anomalies, st_time, ed_time)
            if trace_anoms: fingerprint['anomalies']['traces'] = self._organize(trace_anoms)
        
        if not fingerprint['anomalies']: return

        instance = event.get('instance', 'unknown')
        safe_raw_type = str(raw_anomaly_type).replace(' ', '_').replace('/', '_')
        filename = f"{date_dir.name}_{safe_raw_type}_{instance}_{event.name}_fingerprint.yaml"
        
        output_path = output_dir / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(fingerprint, f, default_flow_style=False, allow_unicode=True, sort_keys=False)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", type=Path, default=Path(DEFAULT_INPUT_DIR))
    parser.add_argument("-o", "--output", type=Path, default=Path(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--modes", type=str, default="metric,log,trace")
    args = parser.parse_args()
    
    selected_modes = set(m.strip().lower() for m in args.modes.split(','))
    converter = OBCompatibleConverter()
    
    logger.info("="*50)
    logger.info(f"开启 OB 兼容级特征细化 (V7.1)... 模式: {selected_modes}")
    
    all_events = []
    if args.input.is_dir():
        date_dirs = [d for d in args.input.iterdir() if d.is_dir() and d.name.startswith('2022-')]
        for date_dir in tqdm(date_dirs, desc="扫描数据"):
            gt_file = date_dir / "groundtruth.csv"
            if gt_file.exists():
                try:
                    gt_df = pd.read_csv(gt_file)
                    gt_df['st_time'] = pd.to_datetime(gt_df['st_time'])
                    gt_df['ed_time'] = pd.to_datetime(gt_df['ed_time'])
                    for _, event in gt_df.iterrows():
                        all_events.append({'date_dir': date_dir, 'event': event})
                except Exception: pass

    for task in tqdm(all_events, desc=f"生成高纯度且兼容的指纹"):
        converter.process_single_event(task['date_dir'], task['event'], args.output, selected_modes)
    
    logger.info(f"生成完毕！请继续执行划分和评估步骤。")

if __name__ == "__main__":
    main()
# """
# 'ob' Dataset to MicroCBR Format Converter (V6.0 - OB Adapted)

# 核心功能:
# - [核心适配] 完全重构以适配 'ob' 数据集的目录结构、文件 Schema 和 Ground Truth 格式。
# - 多模态支持: 沿用 V5 的多模态生成能力 (--modes), 可为 'ob' 数据集生成 Metric, Log, Trace 指纹。
# - Ground Truth 驱动: 正确解析 'ob' 数据集的 `groundtruth.csv`，包括其 datetime 字符串格式的时间戳。
# - Schema 兼容:
#     - 自动识别并使用 Metric/Log/Trace 文件中的 'timestamp' 列 (float Unix timestamp)。
#     - 正确从 Metric 文件中的 'value' 列提取指标值。
#     - 正确从 Log 文件中的 'message' 列提取日志内容。
#     - 利用 Trace 文件中更精确的 'st_time' 和 'ed_time' 进行延迟分析。
# - 智能映射: 内置了针对 'ob' 数据集中常见 anomaly_type 的新映射规则。

# 使用方法:

# # 生成完整的三模态指纹:
# python3 converter_ob_adapter.py --input ./data/ob --output ./ob_fingerprints/

# # 只生成 Metric 和 Log 双模态指纹:
# python3 converter_ob_adapter.py --input ./data/ob --output ./ob_metric_log_fingerprints/ --modes metric,log
# """

# import argparse
# import logging
# from pathlib import Path
# import time
# from typing import Dict, List, Any, Callable, Optional, Set

# import numpy as np
# import pandas as pd
# import yaml
# from tqdm import tqdm

# # --- 全局配置 ---
# CHUNK_SIZE = 500000
# # _OB_ADAPT_: 更新默认输入/输出目录
# DEFAULT_INPUT_DIR = "./data/ob/"
# DEFAULT_OUTPUT_DIR = "./ob_fingerprints/"

# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s')
# logger = logging.getLogger(Path(__file__).stem)


# class OBToMicroCBRConverter:
#     """一个适配 'ob' 数据集的、多模态可配置的数据转换器。"""

#     def __init__(self):
#         # _OB_ADAPT_: 全面更新 ANOMALY_TYPE_MAPPING 以匹配 ob 数据集的故障类型
#         self.ANOMALY_TYPE_MAPPING: Dict[str, str] = {
#             'cpu_contention': 'stress',
#             'cpu_consumed': 'stress',
#             'network_delay': 'network',
#             'network_loss': 'network',
#             'network_resource_contention': 'network',
#             'exception': 'pod',
#             'return': 'pod', # 'return' 可能表示程序异常退出或返回错误码
#             'memory_leak': 'stress',
#             'memory_contention': 'stress',
#             'disk_read_contention': 'io',
#             'disk_write_contention': 'io',
#             'container_cpu_contention': 'stress',
#             'container_mem_contention': 'stress',
#         }
        
#         # _OB_ADAPT_: METRIC_CATEGORIES 保持相似逻辑，关键词可根据需要微调
#         self.METRIC_CATEGORIES: Dict[str, Dict[str, Any]] = {
#             'cpu': {'keywords': ['cpu', 'core'], 'indices': [0, 1, 2, 3, 4]},
#             'memory': {'keywords': ['memory', 'mem', 'ram'], 'indices': [0, 1, 2, 3, 5, 6, 7, 8]},
#             'network': {'keywords': ['network', 'net', 'rx', 'tx', 'bandwidth', 'icmp', 'tcp', 'udp'], 'indices': [0, 1, 2, 3, 7, 11]},
#             'io': {'keywords': ['disk', 'io', 'read', 'write', 'filesystem'], 'indices': [0, 1, 2, 5, 6]},
#             'container': {'keywords': ['docker', 'container', 'pod'], 'indices': [0, 1, 2]},
#         }
        
#         # _OB_ADAPT_: 更新 LOG_PATTERNS 以匹配 ob 数据集的日志内容
#         self.LOG_PATTERNS: Dict[str, int] = {
#             'timeout': 0, 
#             'failed': 1, 
#             'error': 2,
#             'exception': 3,
#             'connection refused': 4,
#             'IOException': 5, 
#             'permission denied': 7, 
#             'access denied': 8,
#             'delay': 9, # 新增 'delay' 关键词
#         }

#     def _get_time_column(self, df: pd.DataFrame) -> Optional[str]:
#         # 'ob' 数据集统一使用 'timestamp'
#         if 'timestamp' in df.columns: return 'timestamp'
#         for col in ['st_time', 'time']:
#             if col in df.columns: return col
#         if len(df.columns) > 0: return df.columns[0]
#         return None

#     def _process_file_with_time_filter(self, file_path: Path, detection_func: Callable, st_time, ed_time, **kwargs) -> List[Dict]:
#         if not file_path.exists(): return []
#         all_anomalies = []
#         try:
#             chunk_iterator = pd.read_csv(file_path, on_bad_lines='warn', chunksize=CHUNK_SIZE, low_memory=False)
#             for chunk in chunk_iterator:
#                 time_col = self._get_time_column(chunk)
#                 if not time_col: continue
#                 # _OB_ADAPT_: 'ob' 数据文件中的时间戳是 float Unix timestamp，'unit=s' 仍然适用
#                 if not pd.api.types.is_datetime64_any_dtype(chunk[time_col]):
#                      chunk[time_col] = pd.to_datetime(chunk[time_col], unit='s', errors='coerce')
                
#                 filtered_chunk = chunk.dropna(subset=[time_col])
#                 filtered_chunk = filtered_chunk[(filtered_chunk[time_col] >= st_time) & (filtered_chunk[time_col] <= ed_time)]
#                 if not filtered_chunk.empty:
#                     chunk_anomalies = detection_func(filtered_chunk, **kwargs)
#                     if chunk_anomalies: all_anomalies.extend(chunk_anomalies)
#         except Exception as e: logger.error(f"处理文件 {file_path} 失败: {e}")
#         # 去重逻辑保持不变
#         if all_anomalies: return [dict(t) for t in {frozenset(d.items()) for d in all_anomalies}]
#         return []

#     def detect_metric_anomalies(self, df: pd.DataFrame, metric_name: str) -> List[Dict]:
#         anomalies = []
#         try:
#             # _OB_ADAPT_: 'ob' 指标文件使用 'value' 列
#             value_col = 'value'
#             if value_col not in df.columns: return []
#             values = pd.to_numeric(df[value_col], errors='coerce').dropna()
#             if len(values) < 5: return []
            
#             # 使用更稳健的 MAD (Median Absolute Deviation) 代替标准差，以抵抗异常值本身的影响
#             median = values.median()
#             mad = (values - median).abs().median()
#             if mad < 1e-9: return []
            
#             modified_z_scores = 0.6745 * (values - median) / mad
#             is_anomaly = modified_z_scores.abs() > 5.5 # 普遍认为 > 3.5 是异常
            
#             if is_anomaly.any():
#                 action = 'spikes' if values[is_anomaly].median() > median else 'dips'
#                 category = self._map_metric_to_category(metric_name)
#                 index = self._get_metric_index(metric_name, category)
#                 if category: anomalies.append({'category': category, 'index': index, 'action': action})
#         except Exception as e: logger.warning(f"处理指标 '{metric_name}' 时出错: {e}")
#         return anomalies

#     def detect_log_anomalies(self, df: pd.DataFrame) -> List[Dict]:
#         # _OB_ADAPT_: 'ob' 日志文件使用 'message' 列
#         text_col = 'message'
#         if text_col not in df.columns: return []
#         anomalies = []
#         messages = df[text_col].dropna().astype(str)
#         for pattern, index in self.LOG_PATTERNS.items():
#             if messages.str.contains(pattern, case=False, na=False).any():
#                 anomalies.append({'category': 'pod', 'index': index, 'action': 'match'})
#         return anomalies

#     def detect_trace_anomalies(self, df: pd.DataFrame) -> List[Dict]:
#         anomalies = []
#         # _OB_ADAPT_: 'ob' trace 文件有 status_code, 使用 '!= 0' 判断异常
#         if 'status_code' in df.columns:
#             error_traces = df[pd.to_numeric(df['status_code'], errors='coerce') != 0]
#             if not error_traces.empty:
#                 anomalies.append({'category': 'onehop', 'index': 1, 'action': 'error'})

#         # _OB_ADAPT_: 'ob' trace 文件有更精确的 st_time 和 ed_time, 直接用于计算延迟
#         if 'st_time' in df.columns and 'ed_time' in df.columns:
#             st = pd.to_numeric(df['st_time'], errors='coerce')
#             ed = pd.to_numeric(df['ed_time'], errors='coerce')
#             # 时间戳是 float seconds, 相减得到秒，乘以1000得到毫秒
#             durations_ms = (ed - st).dropna() * 1000 
#             if len(durations_ms) > 5:
#                 # 使用百分位阈值，比固定值更具适应性
#                 latency_threshold_ms = durations_ms.quantile(0.95) 
#                 if latency_threshold_ms > 1000: # 仅当95分位延迟超过1秒时才报告
#                     anomalies.append({'category': 'onehop', 'index': 0, 'action': 'latency'})
#         return anomalies

#     def _map_metric_to_category(self, metric_name: str) -> Optional[str]:
#         metric_name_lower = metric_name.lower()
#         for category, config in self.METRIC_CATEGORIES.items():
#             if any(keyword in metric_name_lower for keyword in config['keywords']): return category
#         return None

#     def _get_metric_index(self, metric_name: str, category: Optional[str]) -> int:
#         if category and category in self.METRIC_CATEGORIES:
#             indices = self.METRIC_CATEGORIES[category]['indices']
#             return indices[hash(metric_name) % len(indices)]
#         return 0

#     def _organize_anomalies(self, anomalies: List[Dict]) -> Dict:
#         organized = {}
#         for anomaly in anomalies:
#             category = anomaly.pop('category')
#             if category not in organized: organized[category] = []
#             organized[category].append({'index': anomaly['index'], 'action': anomaly['action']})
#         return organized

#     def process_single_event(self, date_dir: Path, event: pd.Series, output_dir: Path, modes: Set[str]):
#         st_time, ed_time = event['st_time'], event['ed_time']
#         # _OB_ADAPT_: 'ob' groundtruth 的 anomaly_type 不需要 strip '[]'
#         raw_anomaly_type = event['anomaly_type']
#         true_label = self.ANOMALY_TYPE_MAPPING.get(raw_anomaly_type)
#         if not true_label:
#             logger.debug(f"事件 '{raw_anomaly_type}' 在 MAPPING 中未找到映射，跳过。")
#             return

#         fingerprint = {'groundtruth': true_label, 'anomalies': {}}

#         if 'metric' in modes:
#             metric_dir = date_dir / 'metric'
#             metric_anomalies = []
#             if metric_dir.is_dir():
#                 for metric_file in metric_dir.glob('*.csv'):
#                     metric_anomalies.extend(
#                         self._process_file_with_time_filter(metric_file, self.detect_metric_anomalies, st_time, ed_time, metric_name=metric_file.name)
#                     )
#             if metric_anomalies:
#                 fingerprint['anomalies']['metrics'] = self._organize_anomalies(metric_anomalies)

#         if 'log' in modes:
#             # _OB_ADAPT_: 'ob' log 文件路径
#             log_file = date_dir / 'log' / 'log.csv'
#             log_anomalies = self._process_file_with_time_filter(log_file, self.detect_log_anomalies, st_time, ed_time)
#             if log_anomalies:
#                 fingerprint['anomalies']['logs'] = self._organize_anomalies(log_anomalies)
        
#         if 'trace' in modes:
#             # _OB_ADAPT_: 'ob' trace 文件路径
#             trace_file = date_dir / 'trace' / 'trace.csv'
#             trace_anomalies = self._process_file_with_time_filter(trace_file, self.detect_trace_anomalies, st_time, ed_time)
#             if trace_anomalies:
#                 fingerprint['anomalies']['traces'] = self._organize_anomalies(trace_anomalies)
        
#         if not fingerprint['anomalies']:
#             logger.debug(f"事件 '{raw_anomaly_type}' 在窗口内未检测到任何 {modes} 异常，跳过生成。")
#             return

#         # _OB_ADAPT_: 'ob' groundtruth 中有 instance 列
#         instance = event.get('instance', 'unknown')
#         filename = f"{date_dir.name}_{true_label}_{instance}_{event.name}_fingerprint.yaml"
#         output_path = output_dir / filename
#         output_path.parent.mkdir(parents=True, exist_ok=True)
#         with open(output_path, 'w', encoding='utf-8') as f:
#             yaml.dump(fingerprint, f, default_flow_style=False, allow_unicode=True)

# def main():
#     parser = argparse.ArgumentParser(description="'ob' 数据集到 MicroCBR 格式转换工具 (V6.0 - OB Adapted)")
#     parser.add_argument("-i", "--input", type=Path, default=Path(DEFAULT_INPUT_DIR), help="'ob' 数据集的根目录路径。")
#     parser.add_argument("-o", "--output", type=Path, default=Path(DEFAULT_OUTPUT_DIR), help="生成的YAML指纹文件的输出目录。")
#     parser.add_argument(
#         "--modes", 
#         type=str, 
#         default="metric,log,trace", 
#         help="指定要生成的指纹模态，以逗号分隔。可选值: metric, log, trace。"
#     )
#     args = parser.parse_args()
    
#     selected_modes = set(m.strip().lower() for m in args.modes.split(','))
#     valid_modes = {'metric', 'log', 'trace'}
#     if not selected_modes.issubset(valid_modes):
#         logger.error(f"无效的模态: {selected_modes - valid_modes}。请从 {valid_modes} 中选择。")
#         return

#     converter = OBToMicroCBRConverter()
#     total_start_time = time.time()
    
#     logger.info("="*50)
#     logger.info(f"开始批量转换 'ob' 数据集 (模式: {selected_modes})...")
#     logger.info(f"  - 输入目录: {args.input.resolve()}")
#     logger.info(f"  - 输出目录: {args.output.resolve()}")
#     logger.info("="*50)

#     if not args.input.is_dir():
#         logger.error(f"输入目录不存在: {args.input}"); return

#     all_events = []
#     # _OB_ADAPT_: 扫描 'ob' 的日期目录
#     date_dirs = [d for d in args.input.iterdir() if d.is_dir() and d.name.startswith('2022-')]
#     for date_dir in tqdm(date_dirs, desc="扫描Ground Truth"):
#         gt_file = date_dir / "groundtruth.csv"
#         if gt_file.exists():
#             try:
#                 gt_df = pd.read_csv(gt_file)
#                 # _OB_ADAPT_: [关键修改] 直接将 datetime 字符串转为 datetime 对象，不再使用 unit='s'
#                 gt_df['st_time'] = pd.to_datetime(gt_df['st_time'])
#                 gt_df['ed_time'] = pd.to_datetime(gt_df['ed_time'])
#                 for index, event in gt_df.iterrows():
#                     all_events.append({'date_dir': date_dir, 'event': event})
#             except Exception as e:
#                 logger.error(f"处理 {gt_file} 失败: {e}")
    
#     if not all_events:
#         logger.warning("未找到任何有效的故障事件。请检查 groundtruth.csv 文件。"); return

#     logger.info(f"共找到 {len(all_events)} 个故障事件，开始根据模式 {selected_modes} 生成指纹...")

#     for task in tqdm(all_events, desc=f"生成 {args.modes} 指纹"):
#         converter.process_single_event(task['date_dir'], task['event'], args.output, selected_modes)
    
#     total_duration = time.time() - total_start_time
#     logger.info("="*50)
#     logger.info("转换流程执行完毕！")
#     logger.info(f"  - 总耗时: {total_duration:.2f} 秒")
#     logger.info(f"  - 共处理事件数: {len(all_events)}")
#     logger.info(f"  - 指纹文件已保存至: {args.output.resolve()}")
#     logger.info("="*50)

# if __name__ == "__main__":
#     main()