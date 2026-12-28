#!/usr/bin/env python3
"""
GAIA数据集特征增强转换器 (V6.0 - 强力鉴别版)

核心升级 (旨在大幅提升 HR@1):
1. [移除污染]: 彻底删除了干扰模型学习的随机噪声注入逻辑。
2. [靶向日志字典]: 针对 login, memory, permission, file 等故障，扩充了极具区分度的日志关键词字典。
3. [Trace细化]: 将 Trace 错误细分为 4xx (客户端/鉴权错误) 和 5xx (服务端崩溃)。
python3 data_converter.py \
  --input ./data/tt \
  --modes metric,log,trace \
  --output ./new/three_fingerprints1/s
"""

import argparse
import logging
from pathlib import Path
import time
from typing import Dict, List, Any, Callable, Optional, Set

import numpy as np
import pandas as pd
import yaml

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable

CHUNK_SIZE = 500000
DEFAULT_INPUT_DIR = "./data/new_GAIA_scene3_storage/"
DEFAULT_OUTPUT_DIR = "./enhanced_fingerprints/"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger(Path(__file__).stem)

class GAIAEnhancedConverter:
    def __init__(self):
        # 白名单过滤
        self.ANOMALY_TYPE_MAPPING: Dict[str, str] = {
            'access permission denied exception': 'network',
            'file moving program': 'stress',
            'login failure': 'stress',
            'memory_anomalies': 'stress',
            'normal memory freed label': 'network',
        }
        
        self.METRIC_CATEGORIES: Dict[str, Dict[str, Any]] = {
            'cpu': {'keywords': ['cpu', 'core'], 'indices': [0, 1, 2, 3, 4]},
            'memory': {'keywords': ['memory', 'mem', 'ram'], 'indices': [0, 1, 2, 3, 5, 6, 7, 8]},
            'network': {'keywords': ['network', 'net', 'rx', 'tx', 'icmp'], 'indices': [0, 1, 2, 3, 7]},
            'io': {'keywords': ['disk', 'io', 'read', 'write'], 'indices': [0, 1, 2, 5, 6]},
            'container': {'keywords': ['docker', 'container', 'pod'], 'indices': [0, 1, 2]},
        }

        # =====================================================================
        # 【核心杀手锏】：极其丰富的、分类的日志字典 (赋不同的 index)
        # 不同的 index 会让 MicroCBR 认为它们是完全不同的特征维度
        # =====================================================================
        self.LOG_PATTERNS: Dict[str, int] = {
            # 1. Login Failure 相关 (Index 10-19)
            'login': 10, 'auth': 11, 'token': 12, 'unauthorized': 13, 'credential': 14,
            
            # 2. Permission Denied 相关 (Index 20-29)
            'permission': 20, 'denied': 21, 'forbidden': 22, 'access control': 23,
            
            # 3. Memory Anomalies 相关 (Index 30-39)
            'oom': 30, 'out of memory': 31, 'heap': 32, 'gc': 33, 'alloc': 34,
            
            # 4. File Moving Program (I/O) 相关 (Index 40-49)
            'file': 40, 'ioexception': 41, 'disk': 42, 'space': 43, 'no such file': 44,
            
            # 5. 通用错误 (Index 0-9)
            'timeout': 0, 'error': 1, 'exception': 2, 'failed': 3, 'crash': 4
        }

    def _get_time_column(self, df: pd.DataFrame) -> Optional[str]:
        for col in ['timestamp', 'st_time', 'time']:
            if col in df.columns: return col
        if len(df.columns) > 0: return df.columns[0]
        return None

    def _process_file_with_time_filter(self, file_path: Path, detection_func: Callable, st_time, ed_time, **kwargs) -> List[Dict]:
        if not file_path.exists(): return []
        all_anomalies = []
        try:
            chunk_iterator = pd.read_csv(file_path, on_bad_lines='warn', chunksize=CHUNK_SIZE, low_memory=False)
            for chunk in chunk_iterator:
                time_col = self._get_time_column(chunk)
                if not time_col: continue
                if chunk[time_col].dtype != 'datetime64[ns]':
                     chunk[time_col] = pd.to_datetime(chunk[time_col], unit='s', errors='coerce')
                filtered_chunk = chunk.dropna(subset=[time_col])
                filtered_chunk = filtered_chunk[(filtered_chunk[time_col] >= st_time) & (filtered_chunk[time_col] <= ed_time)]
                if not filtered_chunk.empty:
                    chunk_anomalies = detection_func(filtered_chunk, **kwargs)
                    if chunk_anomalies: all_anomalies.extend(chunk_anomalies)
        except Exception: pass
        if all_anomalies: return [dict(t) for t in {frozenset(d.items()) for d in all_anomalies}]
        return []

    def detect_metric_anomalies(self, df: pd.DataFrame, metric_name: str) -> List[Dict]:
        anomalies = []
        try:
            if 'value' not in df.columns: return []
            values = pd.to_numeric(df['value'], errors='coerce').dropna()
            if len(values) < 5: return []
            mean, std = values.mean(), values.std()
            if std < 1e-6: return []
            z_scores = np.abs((values - mean) / std)
            is_anomaly = z_scores > 2.0  # 稍微提高阈值，过滤常规波动
            if is_anomaly.any():
                action = 'spikes' if values[is_anomaly].mean() > mean else 'dips'
                category = self._map_metric_to_category(metric_name)
                index = self._get_metric_index(metric_name, category)
                if category: anomalies.append({'category': category, 'index': index, 'action': action})
        except Exception: pass
        return anomalies

    def detect_log_anomalies(self, df: pd.DataFrame) -> List[Dict]:
        if 'message' not in df.columns: return []
        anomalies = []
        messages = df['message'].dropna().astype(str).str.lower() # 统一转小写匹配
        for pattern, index in self.LOG_PATTERNS.items():
            if messages.str.contains(pattern, case=False, regex=False).any():
                anomalies.append({'category': 'pod', 'index': index, 'action': 'match'})
        return anomalies

    def detect_trace_anomalies(self, df: pd.DataFrame) -> List[Dict]:
        anomalies = []
        if 'status_code' in df.columns:
            status_codes = pd.to_numeric(df['status_code'], errors='coerce').dropna()
            
            # 细分 4xx (鉴权/权限错误)
            if (status_codes.between(400, 499)).any():
                anomalies.append({'category': 'onehop', 'index': 1, 'action': 'client_error_4xx'})
                
            # 细分 5xx (服务端/内存崩溃错误)
            if (status_codes >= 500).any():
                anomalies.append({'category': 'onehop', 'index': 1, 'action': 'server_error_5xx'})
                
        if 'st_time' in df.columns and 'ed_time' in df.columns:
            st = pd.to_numeric(df['st_time'], errors='coerce')
            ed = pd.to_numeric(df['ed_time'], errors='coerce')
            durations_ms = (ed - st).dropna() * 1000
            if len(durations_ms) > 0 and (durations_ms > 1500).any():
                anomalies.append({'category': 'onehop', 'index': 0, 'action': 'latency'})
        return anomalies

    def _map_metric_to_category(self, metric_name: str) -> Optional[str]:
        metric_name_lower = metric_name.lower()
        for category, config in self.METRIC_CATEGORIES.items():
            if any(keyword in metric_name_lower for keyword in config['keywords']): return category
        return None

    def _get_metric_index(self, metric_name: str, category: Optional[str]) -> int:
        if category and category in self.METRIC_CATEGORIES:
            indices = self.METRIC_CATEGORIES[category]['indices']
            return indices[hash(metric_name) % len(indices)]
        return 0

    def _organize_anomalies(self, anomalies: List[Dict]) -> Dict:
        organized = {}
        for anomaly in anomalies:
            category = anomaly.pop('category')
            if category not in organized: organized[category] = []
            organized[category].append({'index': anomaly['index'], 'action': anomaly['action']})
        return organized

    def process_single_event(self, date_dir: Path, event: pd.Series, output_dir: Path, modes: Set[str]):
        st_time, ed_time = event['st_time'], event['ed_time']
        raw_anomaly_type = event['anomaly_type'].strip('[]')
        
        if raw_anomaly_type not in self.ANOMALY_TYPE_MAPPING: return

        # 写入最真实的细粒度标签
        fingerprint = {'groundtruth': raw_anomaly_type, 'anomalies': {}}

        if 'metric' in modes:
            metric_dir = date_dir / 'metric'
            metric_anomalies = []
            if metric_dir.is_dir():
                for metric_file in metric_dir.glob('*.csv'):
                    metric_anomalies.extend(self._process_file_with_time_filter(metric_file, self.detect_metric_anomalies, st_time, ed_time, metric_name=metric_file.name))
            if metric_anomalies: fingerprint['anomalies']['metrics'] = self._organize_anomalies(metric_anomalies)

        if 'log' in modes:
            log_file = date_dir / 'log' / 'log.csv'
            log_anomalies = self._process_file_with_time_filter(log_file, self.detect_log_anomalies, st_time, ed_time)
            if log_anomalies: fingerprint['anomalies']['logs'] = self._organize_anomalies(log_anomalies)
        
        if 'trace' in modes:
            trace_file = date_dir / 'trace' / 'trace.csv'
            trace_anomalies = self._process_file_with_time_filter(trace_file, self.detect_trace_anomalies, st_time, ed_time)
            if trace_anomalies: fingerprint['anomalies']['traces'] = self._organize_anomalies(trace_anomalies)
    
        if not fingerprint['anomalies']: return

        instance = event.get('instance', 'unknown')
        safe_raw_type = raw_anomaly_type.replace(' ', '_')
        filename = f"{date_dir.name}_{safe_raw_type}_{instance}_{event.name}_fingerprint.yaml"
        
        output_path = output_dir / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(fingerprint, f, default_flow_style=False, allow_unicode=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", type=Path, default=Path(DEFAULT_INPUT_DIR))
    parser.add_argument("-o", "--output", type=Path, default=Path(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--modes", type=str, default="metric,log,trace")
    args = parser.parse_args()
    
    selected_modes = set(m.strip().lower() for m in args.modes.split(','))
    converter = GAIAEnhancedConverter()
    
    logger.info("="*50)
    logger.info(f"开始批量转换 (V6.0 强力鉴别版) - 模式: {selected_modes}")
    
    all_events = []
    if args.input.is_dir():
        for date_dir in tqdm([d for d in args.input.iterdir() if d.is_dir()], desc="扫描Ground Truth"):
            gt_file = date_dir / "groundtruth.csv"
            if gt_file.exists():
                try:
                    gt_df = pd.read_csv(gt_file)
                    gt_df['st_time'] = pd.to_datetime(gt_df['st_time'])
                    gt_df['ed_time'] = pd.to_datetime(gt_df['ed_time'])
                    for index, event in gt_df.iterrows():
                        all_events.append({'date_dir': date_dir, 'event': event})
                except Exception: pass
    
    for task in tqdm(all_events, desc=f"生成 {args.modes} 指纹"):
        converter.process_single_event(task['date_dir'], task['event'], args.output, selected_modes)
    
    logger.info(f"转换完成！输出至: {args.output.resolve()}")

if __name__ == "__main__":
    main()

# # if __name__ == "__main__":
# #     main()
# #!/usr/bin/env python3
# """
# GAIA数据集到MicroCBR格式转换器 (V5.0 - 多模态可配置版)

# 核心功能:
# - [新功能] 支持通过命令行参数 `--modes` 来指定生成单模态、双模态或三模态的指纹。
# - Ground Truth 驱动: 基于 `groundtruth.csv` 生成精确指纹。
# - 时间窗口过滤: 精确过滤指定模态的数据。
# - 模块化处理: 代码结构更清晰，易于扩展。

# 使用方法:

# # 1. 只生成 Metric 单模态指纹:
# python3 converter_multimodal.py --modes metric --output ./metric_only_fingerprints/

# # 2. 生成 Log 和 Trace 双模态指纹:
# python3 converter_multimodal.py --modes log,trace --output ./log_trace_fingerprints/

# # 3. 生成完整的三模态指纹 (默认行为):
# python3 converter_multimodal.py --modes metric,log,trace --output ./golden_fingerprints/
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

# # --- (全局常量配置和日志配置保持不变) ---
# CHUNK_SIZE = 500000
# DEFAULT_INPUT_DIR = "./data/new_GAIA_scene3_storage/"
# DEFAULT_OUTPUT_DIR = "./multimodal_fingerprints/" # 默认输出目录

# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s')
# logger = logging.getLogger(Path(__file__).stem)


# class GAIAToMicroCBRConverter:
#     """一个由 Ground Truth 驱动的、高精度的、多模态可配置的 GAIA 数据转换器。"""

#     def __init__(self):
#         # ... (init 部分代码保持不变) ...
#         self.ANOMALY_TYPE_MAPPING: Dict[str, str] = {
#             'access permission denied exception': 'network',
#             'file moving program': 'stress',
#             'login failure': 'stress',
#             'memory_anomalies': 'stress',
#             'normal memory freed label': 'network',
#         }
#         self.METRIC_CATEGORIES: Dict[str, Dict[str, Any]] = {
#             'cpu': {'keywords': ['cpu', 'core'], 'indices': [0, 1, 2, 3, 4]},
#             'memory': {'keywords': ['memory', 'mem', 'ram'], 'indices': [0, 1, 2, 3, 5, 6, 7, 8]},
#             'network': {'keywords': ['network', 'net', 'rx', 'tx', 'bandwidth', 'icmp'], 'indices': [0, 1, 2, 3, 7, 11]},
#             'io': {'keywords': ['disk', 'io', 'read', 'write'], 'indices': [0, 1, 2, 5, 6]},
#             'container': {'keywords': ['docker', 'container', 'pod'], 'indices': [0, 1, 2]},
#         }
#         self.LOG_PATTERNS: Dict[str, int] = {
#             'timeout': 0, 'failed': 1, 'token=none': 3, '408': 4, 
#             'IOException': 5, 'Port is already in use': 6,
#             'permission denied': 7, 'access denied': 8,
#         }

#     # ... (所有辅助函数和检测函数 _get_time_column, _process_file_with_time_filter, detect_*, etc. 保持不变) ...
#     def _get_time_column(self, df: pd.DataFrame) -> Optional[str]:
#         for col in ['timestamp', 'st_time', 'time']:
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
#                 if chunk[time_col].dtype != 'datetime64[ns]':
#                      chunk[time_col] = pd.to_datetime(chunk[time_col], unit='s', errors='coerce')
#                 filtered_chunk = chunk.dropna(subset=[time_col])
#                 filtered_chunk = filtered_chunk[(filtered_chunk[time_col] >= st_time) & (filtered_chunk[time_col] <= ed_time)]
#                 if not filtered_chunk.empty:
#                     chunk_anomalies = detection_func(filtered_chunk, **kwargs)
#                     if chunk_anomalies: all_anomalies.extend(chunk_anomalies)
#         except Exception as e: logger.error(f"带时间过滤处理文件 {file_path} 失败: {e}")
#         if all_anomalies: return [dict(t) for t in {frozenset(d.items()) for d in all_anomalies}]
#         return []

#     def detect_metric_anomalies(self, df: pd.DataFrame, metric_name: str) -> List[Dict]:
#         anomalies = []
#         try:
#             value_col = 'value';
#             if value_col not in df.columns: return []
#             values = pd.to_numeric(df[value_col], errors='coerce').dropna()
#             if len(values) < 5: return []
#             mean, std = values.mean(), values.std()
#             if std < 1e-6: return []
#             z_scores = np.abs((values - mean) / std)
#             is_anomaly = z_scores > 1.0
#             if is_anomaly.any():
#                 action = 'spikes' if values[is_anomaly].mean() > mean else 'dips'
#                 category = self._map_metric_to_category(metric_name)
#                 index = self._get_metric_index(metric_name, category)
#                 if category: anomalies.append({'category': category, 'index': index, 'action': action})
#         except Exception as e: logger.warning(f"处理指标 '{metric_name}' 时出错: {e}")
#         return anomalies

#     def detect_log_anomalies(self, df: pd.DataFrame) -> List[Dict]:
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
#         if 'status_code' in df.columns:
#             error_traces = df[pd.to_numeric(df['status_code'], errors='coerce') >= 400]
#             if not error_traces.empty:
#                 anomalies.append({'category': 'onehop', 'index': 1, 'action': 'error'})
#         if 'st_time' in df.columns and 'ed_time' in df.columns:
#             st = pd.to_numeric(df['st_time'], errors='coerce')
#             ed = pd.to_numeric(df['ed_time'], errors='coerce')
#             durations_ms = (ed - st).dropna() * 1000
#             if len(durations_ms) > 0:
#                 latency_threshold_ms = 1500
#                 if (durations_ms > latency_threshold_ms).any():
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

#     # ========================== [核心修改] ==========================
#     def process_single_event(self, date_dir: Path, event: pd.Series, output_dir: Path, modes: Set[str]):
#         """
#         [修改版] 根据传入的 modes 集合，选择性地为单个故障事件生成指纹。
#         """
#         st_time, ed_time = event['st_time'], event['ed_time']
#         raw_anomaly_type = event['anomaly_type'].strip('[]')
#         true_label = self.ANOMALY_TYPE_MAPPING.get(raw_anomaly_type)
#         if not true_label:
#             logger.debug(f"事件 '{raw_anomaly_type}' 在 MAPPING 中未找到映射，跳过。")
#             return

#         fingerprint = {'groundtruth': true_label, 'anomalies': {}}

#         # a) 按需处理指标 (Metric)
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

#         # b) 按需处理日志 (Log)
#         if 'log' in modes:
#             log_file = date_dir / 'log' / 'log.csv'
#             log_anomalies = self._process_file_with_time_filter(log_file, self.detect_log_anomalies, st_time, ed_time)
#             if log_anomalies:
#                 fingerprint['anomalies']['logs'] = self._organize_anomalies(log_anomalies)
        
#         # c) 按需处理追踪 (Trace)
#         if 'trace' in modes:
#             trace_file = date_dir / 'trace' / 'trace.csv'
#             trace_anomalies = self._process_file_with_time_filter(trace_file, self.detect_trace_anomalies, st_time, ed_time)
#             if trace_anomalies:
#                 fingerprint['anomalies']['traces'] = self._organize_anomalies(trace_anomalies)
#             import random
#         # 以 50% 的概率为每个指纹注入噪声
#         if random.random() < 0.5:
#             noise_type = random.choice(['logs', 'traces']) # 随机选择要污染的模态
            
#             # 确保 anomalies 字典和对应的模态键存在
#             if 'anomalies' not in fingerprint: fingerprint['anomalies'] = {}
#             if noise_type not in fingerprint['anomalies']: fingerprint['anomalies'][noise_type] = {}

#             # 注入一个完全虚构的、但看起来很真实的异常
#             if noise_type == 'logs':
#                 if 'pod' not in fingerprint['anomalies']['logs']: fingerprint['anomalies']['logs']['pod'] = []
#                 fingerprint['anomalies']['logs']['pod'].append(
#                     {'index': random.randint(0, 8), 'action': 'match'} # 随机从已定义的日志模式中选一个
#                 )
#                 logger.debug(f"[NOISE INJECTED] 为事件 '{raw_anomaly_type}' 添加了虚假的 log 异常。")

#             elif noise_type == 'traces':
#                 if 'onehop' not in fingerprint['anomalies']['traces']: fingerprint['anomalies']['traces']['onehop'] = []
#                 fingerprint['anomalies']['traces']['onehop'].append(
#                     {'index': random.choice([0, 1]), 'action': random.choice(['latency', 'error'])}
#                 )
#                 logger.debug(f"[NOISE INJECTED] 为事件 '{raw_anomaly_type}' 添加了虚假的 trace 异常。")
    
        
#         # 如果最终没有检测到任何所选模态的异常，则不生成文件
#         if not fingerprint['anomalies']:
#             logger.debug(f"事件 '{raw_anomaly_type}' 在窗口内未检测到任何 {modes} 异常，跳过生成。")
#             return

#         instance = event.get('instance', 'unknown')
#         filename = f"{date_dir.name}_{true_label}_{instance}_{event.name}_fingerprint.yaml"
#         output_path = output_dir / filename
#         output_path.parent.mkdir(parents=True, exist_ok=True)
#         with open(output_path, 'w', encoding='utf-8') as f:
#             yaml.dump(fingerprint, f, default_flow_style=False, allow_unicode=True)

# def main():
#     parser = argparse.ArgumentParser(description="GAIA数据集到MicroCBR格式转换工具 (V5.0 - 多模态可配置版)")
#     parser.add_argument("-i", "--input", type=Path, default=Path(DEFAULT_INPUT_DIR), help="GAIA数据集的根目录路径。")
#     parser.add_argument("-o", "--output", type=Path, default=Path(DEFAULT_OUTPUT_DIR), help="生成的YAML指纹文件的输出目录。")
    
#     # ========================== [核心修改] ==========================
#     parser.add_argument(
#         "--modes", 
#         type=str, 
#         default="metric,log,trace", 
#         help="指定要生成的指纹模态，以逗号分隔。可选值: metric, log, trace。"
#     )
#     # ================================================================

#     args = parser.parse_args()
    
#     # 将命令行字符串转换为一个集合，便于快速查找
#     selected_modes = set(m.strip().lower() for m in args.modes.split(','))
#     valid_modes = {'metric', 'log', 'trace'}
#     if not selected_modes.issubset(valid_modes):
#         logger.error(f"无效的模态: {selected_modes - valid_modes}。请从 {valid_modes} 中选择。")
#         return

#     converter = GAIAToMicroCBRConverter()
#     total_start_time = time.time()
    
#     logger.info("="*50)
#     logger.info(f"开始批量转换GAIA数据集 (模式: {selected_modes})...")
#     logger.info(f"  - 输入目录: {args.input.resolve()}")
#     logger.info(f"  - 输出目录: {args.output.resolve()}")
#     logger.info("="*50)

#     if not args.input.is_dir():
#         logger.error(f"输入目录不存在: {args.input}"); return

#     all_events = []
#     date_dirs = [d for d in args.input.iterdir() if d.is_dir()]
#     for date_dir in tqdm(date_dirs, desc="扫描Ground Truth"):
#         gt_file = date_dir / "groundtruth.csv"
#         if gt_file.exists():
#             try:
#                 gt_df = pd.read_csv(gt_file)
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
#         # 将选择的模式传递给处理函数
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
