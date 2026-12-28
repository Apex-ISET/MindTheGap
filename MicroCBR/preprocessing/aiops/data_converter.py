#  #!/usr/bin/env python3
# # --- START OF FILE: data_converter.py (V6.2 - 中文标签映射版) ---

# """
# AIOpsData22数据集到MicroCBR格式转换器 (V6.2 - 中文标签映射版)

# 核心功能:
# - [智能映射] 新增中文 `failure_type` 到标准化英文标签的自动映射功能。
# - [完全适配] 针对 AIOpsData22 数据集的目录结构、文件格式和数据 Schema 进行了全面重构。
# - [多模态可配置] 支持通过命令行参数 `--modes` 来指定生成单模态、双模态或三模态的指纹。
# - [Ground Truth 驱动] 基于中央 /groundtruth/*.json 文件生成指紋，并将瞬时事件扩展为分析窗口。

# 使用方法:
# (与之前版本相同)
# python3 data_converter.py --input /path/to/AIOpsData22 --modes metric,log,trace --output ./aiops_golden_fingerprints/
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

# # --- 配置 ---
# CHUNK_SIZE = 500000
# DEFAULT_INPUT_DIR = "./data/aiops/"
# DEFAULT_OUTPUT_DIR = "./aiops_multimodal_fingerprints/"

# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s')
# logger = logging.getLogger(Path(__file__).stem)


# class DataToMicroCBRConverter:
#     """一个由 Ground Truth 驱动的、高精度的、多模态可配置的数据转换器。"""

#     def __init__(self):
#         # =================================================================================
#         # [ 核心修改 1: 定义中文关键字到英文类别的映射规则 ]
#         #   - 键 (key) 是我们系统内部使用的标准英文标签。
#         #   - 值 (value) 是一个列表，包含了所有可以指向该标签的中文关键字。
#         # =================================================================================
#         self.FAILURE_TYPE_KEYWORDS: Dict[str, List[str]] = {
#             'stress':  ['cpu', 'CPU', '内存'],  # 匹配 "CPU故障", "cpu负载", "内存消耗" 等
#             'io':      ['io', 'IO', '磁盘'],    # 匹配 "读io负载", "磁盘读IO消耗" 等
#             'network': ['网络'],             # 匹配 "网络丢包", "网络资源包重复发送" 等
#             'pod':     ['容器']              # 匹配 "k8s容器..." 等，作为对容器级别故障的补充
#         }

#         self.METRIC_CATEGORIES: Dict[str, Dict[str, Any]] = {
#             'cpu': {'keywords': ['cpu', 'core'], 'indices': [0, 1, 2, 3, 4]},
#             'memory': {'keywords': ['memory', 'mem', 'ram'], 'indices': [0, 1, 2, 3, 5, 6, 7, 8]},
#             'network': {'keywords': ['network', 'net', 'rx', 'tx', 'bandwidth', 'icmp', 'socket', 'tcp'], 'indices': [0, 1, 2, 3, 7, 11]},
#             'io': {'keywords': ['disk', 'io', 'read', 'write', 'filesystem'], 'indices': [0, 1, 2, 5, 6]},
#             'container': {'keywords': ['docker', 'container', 'pod'], 'indices': [0, 1, 2]},
#         }
#         self.LOG_PATTERNS: Dict[str, int] = {
#             'timeout': 0, 'failed': 1, 'error': 2, 'exception': 3,
#             'connection refused': 4, 'ioexception': 5, 'unavailable': 6,
#             'permission denied': 7, 'access denied': 8,
#         }

#     # =================================================================================
#     # [ 核心修改 2: 新增一个辅助函数，用于执行“翻译”/“归类” ]
#     # =================================================================================
#     def _map_failure_type_to_category(self, failure_str: str) -> Optional[str]:
#         """根据关键字，将中文故障描述映射到标准英文类别。"""
#         # 优先匹配更具体的类别
#         for category in ['stress', 'io', 'network', 'pod']:
#             keywords = self.FAILURE_TYPE_KEYWORDS[category]
#             for keyword in keywords:
#                 if keyword in failure_str:
#                     return category
#         return None # 如果所有关键字都未匹配，则返回 None

#     def _get_time_column(self, df: pd.DataFrame) -> Optional[str]:
#         # (此函数及以下所有 detect_* 和 _process_* 函数保持不变)
#         if 'timestamp' in df.columns: return 'timestamp'
#         for col in ['st_time', 'time']:
#             if col in df.columns: return col
#         if len(df.columns) > 0: return df.columns[0]
#         return None

#     def _process_file_with_time_filter(self, file_path: Path, detection_func: Callable, st_time, ed_time, time_unit: str, **kwargs) -> List[Dict]:
#         if not file_path.exists(): return []
#         all_anomalies = []
#         try:
#             chunk_iterator = pd.read_csv(file_path, on_bad_lines='warn', chunksize=CHUNK_SIZE, low_memory=False)
#             for chunk in chunk_iterator:
#                 time_col = self._get_time_column(chunk)
#                 if not time_col: continue
#                 chunk[time_col] = pd.to_datetime(chunk[time_col], unit=time_unit, errors='coerce')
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
#         value_col = 'value'
#         if value_col not in df.columns: return []
#         values = pd.to_numeric(df[value_col], errors='coerce').dropna()
#         if len(values) < 5: return []
#         mean, std = values.mean(), values.std()
#         if std < 1e-6: return []
#         z_scores = np.abs((values - mean) / std)
#         is_anomaly = z_scores > 2.0
#         if is_anomaly.any():
#             action = 'spikes' if values[is_anomaly].mean() > mean else 'dips'
#             category = self._map_metric_to_category(metric_name)
#             index = self._get_metric_index(metric_name, category)
#             if category: anomalies.append({'category': category, 'index': index, 'action': action})
#         return anomalies

#     def detect_log_anomalies(self, df: pd.DataFrame) -> List[Dict]:
#         text_col = 'value'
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
#             error_traces = df[pd.to_numeric(df['status_code'], errors='coerce') != 0]
#             if not error_traces.empty:
#                 anomalies.append({'category': 'onehop', 'index': 1, 'action': 'error'})
#         if 'duration' in df.columns:
#             durations_ms = pd.to_numeric(df['duration'], errors='coerce').dropna() / 1000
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

#     def process_single_event(self, date_dir: Path, event: pd.Series, output_dir: Path, modes: Set[str]):
#         st_time, ed_time = event['st_time'], event['ed_time']
#         # 'anomaly_type' 现在已经是我们映射好的标准英文标签了
#         true_label = event['anomaly_type']
#         fingerprint = {'groundtruth': true_label, 'anomalies': {}}

#         if 'metric' in modes:
#             metric_dir = date_dir / 'cloudbed' / 'metric'
#             metric_anomalies = []
#             if metric_dir.is_dir():
#                 for metric_file in metric_dir.rglob('*.csv'):
#                     metric_anomalies.extend(
#                         self._process_file_with_time_filter(
#                             metric_file, self.detect_metric_anomalies, st_time, ed_time, 
#                             time_unit='s', metric_name=metric_file.name
#                         )
#                     )
#             if metric_anomalies:
#                 fingerprint['anomalies']['metrics'] = self._organize_anomalies(metric_anomalies)

#         if 'log' in modes:
#             log_dir = date_dir / 'cloudbed' / 'log'
#             log_anomalies = []
#             if log_dir.is_dir():
#                  for log_file in log_dir.rglob('*.csv'):
#                     log_anomalies.extend(
#                         self._process_file_with_time_filter(
#                             log_file, self.detect_log_anomalies, st_time, ed_time, time_unit='s'
#                         )
#                     )
#             if log_anomalies:
#                 fingerprint['anomalies']['logs'] = self._organize_anomalies(log_anomalies)
        
#         if 'trace' in modes:
#             trace_dir = date_dir / 'cloudbed' / 'trace'
#             trace_anomalies = []
#             if trace_dir.is_dir():
#                 for trace_file in trace_dir.rglob('*.csv'):
#                     trace_anomalies.extend(
#                         self._process_file_with_time_filter(
#                             trace_file, self.detect_trace_anomalies, st_time, ed_time, time_unit='ms'
#                         )
#                     )
#             if trace_anomalies:
#                 fingerprint['anomalies']['traces'] = self._organize_anomalies(trace_anomalies)
        
#         if not fingerprint['anomalies']:
#             logger.debug(f"事件 '{true_label}' 在窗口内未检测到任何 {modes} 异常，跳过生成。")
#             return

#         instance = event.get('cmdb_id', 'unknown')
#         event_id = event.get('timestamp', int(time.time())) 
#         filename = f"{date_dir.name}_{true_label}_{instance}_{event_id}_fingerprint.yaml"
#         output_path = output_dir / filename
#         output_path.parent.mkdir(parents=True, exist_ok=True)
#         with open(output_path, 'w', encoding='utf-8') as f:
#             yaml.dump(fingerprint, f, default_flow_style=False, allow_unicode=True)

# def main():
#     parser = argparse.ArgumentParser(description="AIOpsData22数据集到MicroCBR格式转换工具 (V6.2 - 中文标签映射版)")
#     # (命令行参数部分保持不变)
#     parser.add_argument("-i", "--input", type=Path, default=Path(DEFAULT_INPUT_DIR), help="AIOpsData22数据集的根目录路径。")
#     parser.add_argument("-o", "--output", type=Path, default=Path(DEFAULT_OUTPUT_DIR), help="生成的YAML指纹文件的输出目录。")
#     parser.add_argument("--modes", type=str, default="metric,log,trace", help="指定要生成的指纹模态，以逗号分隔。")
#     args = parser.parse_args()
    
#     selected_modes = set(m.strip().lower() for m in args.modes.split(','))
#     valid_modes = {'metric', 'log', 'trace'}
#     if not selected_modes.issubset(valid_modes):
#         logger.error(f"无效的模态: {selected_modes - valid_modes}。"); return

#     converter = DataToMicroCBRConverter()
#     total_start_time = time.time()
    
#     logger.info("="*50)
#     logger.info(f"开始批量转换AIOpsData22数据集 (模式: {selected_modes})...")
#     logger.info(f"  - 输入目录: {args.input.resolve()}")
#     logger.info(f"  - 输出目录: {args.output.resolve()}")
#     logger.info("="*50)

#     if not args.input.is_dir():
#         logger.error(f"输入目录不存在: {args.input}"); return

#     logger.info("扫描 /groundtruth 目录...")
#     gt_dir = args.input / 'groundtruth'
#     if not gt_dir.is_dir():
#         logger.error(f"Ground Truth 目录不存在: {gt_dir}"); return
#     all_gt_files = list(gt_dir.glob("*.json"))
#     if not all_gt_files:
#         logger.warning(f"在 {gt_dir} 中未找到任何 groundtruth JSON 文件。"); return

#     all_events_list = []
#     for f in tqdm(all_gt_files, desc="加载Ground Truth JSON"):
#         try:
#             df = pd.read_json(f)
#             date_str = f.stem.replace('groundtruth-', '')
#             df['date_dir'] = args.input / date_str
#             all_events_list.append(df)
#         except Exception as e:
#             logger.error(f"处理 {f} 失败: {e}")

#     if not all_events_list:
#         logger.warning("未能加载任何有效的故障事件。"); return
    
#     all_events_df = pd.concat(all_events_list, ignore_index=True)
    
#     # =================================================================================
#     # [ 核心修改 3: 在主函数中应用映射逻辑 ]
#     # =================================================================================
#     # 1. 应用映射函数，将中文描述转换为标准英文标签，并存入新列 'anomaly_type'
#     all_events_df['anomaly_type'] = all_events_df['failure_type'].apply(converter._map_failure_type_to_category)
    
#     # 2. 过滤掉那些无法映射的事件，并打印警告
#     unmapped_count = all_events_df['anomaly_type'].isnull().sum()
#     if unmapped_count > 0:
#         logger.warning(f"{unmapped_count} 个故障事件因 'failure_type' 无法匹配任何关键字而被跳过。")
#         # 获取一些无法映射的例子以帮助调试
#         unmapped_examples = all_events_df[all_events_df['anomaly_type'].isnull()]['failure_type'].unique()[:5]
#         logger.warning(f"无法映射的 'failure_type' 示例: {list(unmapped_examples)}")
    
#     all_events_df.dropna(subset=['anomaly_type'], inplace=True)
#     # =================================================================================

#     all_events_df['event_time'] = pd.to_datetime(all_events_df['timestamp'], unit='s')
#     time_window = pd.Timedelta(minutes=5)
#     all_events_df['st_time'] = all_events_df['event_time'] - time_window
#     all_events_df['ed_time'] = all_events_df['event_time'] + time_window
    
#     logger.info(f"共找到 {len(all_events_df)} 个可处理的故障事件，开始根据模式 {selected_modes} 生成指纹...")

#     tasks = [{'date_dir': row['date_dir'], 'event': row} for _, row in all_events_df.iterrows()]

#     for task in tqdm(tasks, desc=f"生成 {args.modes} 指纹"):
#         converter.process_single_event(task['date_dir'], task['event'], args.output, selected_modes)
    
#     total_duration = time.time() - total_start_time
#     logger.info("="*50)
#     logger.info("转换流程执行完毕！")
#     logger.info(f"  - 总耗时: {total_duration:.2f} 秒")
#     logger.info(f"  - 共处理事件数: {len(tasks)}")
#     logger.info(f"  - 指纹文件已保存至: {args.output.resolve()}")
#     logger.info("="*50)

# if __name__ == "__main__":
#     main()
# # --- END OF FILE: data_converter.py (V6.2 - 中文标签映射版) ---

#!/usr/bin/env python3
# --- START OF FILE: data_converter_rq3.py (V7.0 - RQ3数据集适配版) ---

"""
RQ3数据集到MicroCBR格式转换器 (V7.0)

核心功能:
- [RQ3适配] 针对RQ3数据集的新目录结构和CSV格式ground truth进行适配
- [完整映射] 使用提供的ANOMALY_TYPE_MAPPING字典进行中文到英文标签映射
- [多模态可配置] 支持通过命令行参数 `--modes` 来指定生成单模态、双模态或三模态的指纹
- [Ground Truth 驱动] 基于每个日期目录下的 groundtruth.csv 文件生成指纹

使用方法:
python3 data_converter_rq3.py --input ./data/aiops/ --modes metric,log,trace --output ./rq3_fingerprints/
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

# --- 配置 ---
CHUNK_SIZE = 500000
DEFAULT_INPUT_DIR = "./data/aiops/"
DEFAULT_OUTPUT_DIR = "./rq3_multimodal_fingerprints/"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger(Path(__file__).stem)


class DataToMicroCBRConverter:
    """一个由 Ground Truth 驱动的、高精度的、多模态可配置的数据转换器（RQ3版本）。"""

    def __init__(self):
        # =================================================================================
        # [ 核心修改 1: 使用提供的完整ANOMALY_TYPE_MAPPING字典 ]
        # =================================================================================
        self.ANOMALY_TYPE_MAPPING: Dict[str, str] = {
            'k8s容器cpu负载': 'io',
            'k8s容器内存负载': 'io',
            'k8s容器写io负载': 'io',
            'k8s容器网络丢包': 'io',
            'k8s容器网络延迟': 'io',
            'k8s容器网络资源包损坏': 'io',
            'k8s容器网络资源包重复发送': 'io',
            'k8s容器读io负载': 'io',
            'k8s容器进程中止': 'io',
            'node 内存消耗': 'io',
            'node 磁盘写IO消耗': 'io',
            'node 磁盘空间消耗': 'io',
            'node 磁盘读IO消耗': 'io',
            'node节点CPU故障': 'io',
            'node节点CPU爬升': 'io',
        }

        self.METRIC_CATEGORIES: Dict[str, Dict[str, Any]] = {
            'cpu': {'keywords': ['cpu', 'core'], 'indices': [0, 1, 2, 3, 4]},
            'memory': {'keywords': ['memory', 'mem', 'ram'], 'indices': [0, 1, 2, 3, 5, 6, 7, 8]},
            'network': {'keywords': ['network', 'net', 'rx', 'tx', 'bandwidth', 'icmp', 'socket', 'tcp'], 'indices': [0, 1, 2, 3, 7, 11]},
            'io': {'keywords': ['disk', 'io', 'read', 'write', 'filesystem'], 'indices': [0, 1, 2, 5, 6]},
            'container': {'keywords': ['docker', 'container', 'pod'], 'indices': [0, 1, 2]},
        }
        self.LOG_PATTERNS: Dict[str, int] = {
            'timeout': 0, 'failed': 1, 'error': 2, 'exception': 3,
            'connection refused': 4, 'ioexception': 5, 'unavailable': 6,
            'permission denied': 7, 'access denied': 8,
        }

    def _map_failure_type_to_category(self, failure_str: str) -> Optional[str]:
        """使用ANOMALY_TYPE_MAPPING字典直接映射故障类型。"""
        # 直接查找精确匹配
        return self.ANOMALY_TYPE_MAPPING.get(failure_str, None)

    def _get_time_column(self, df: pd.DataFrame) -> Optional[str]:
        """智能识别时间列。"""
        if 'timestamp' in df.columns:
            return 'timestamp'
        for col in ['st_time', 'time']:
            if col in df.columns:
                return col
        if len(df.columns) > 0:
            return df.columns[0]
        return None

    def _process_file_with_time_filter(self, file_path: Path, detection_func: Callable, 
                                       st_time, ed_time, time_unit: str, **kwargs) -> List[Dict]:
        """处理单个文件并应用时间过滤。"""
        if not file_path.exists():
            return []
        
        all_anomalies = []
        try:
            chunk_iterator = pd.read_csv(file_path, on_bad_lines='warn', 
                                        chunksize=CHUNK_SIZE, low_memory=False)
            for chunk in chunk_iterator:
                time_col = self._get_time_column(chunk)
                if not time_col:
                    continue
                
                # 转换时间列
                chunk[time_col] = pd.to_datetime(chunk[time_col], unit=time_unit, errors='coerce')
                filtered_chunk = chunk.dropna(subset=[time_col])
                
                # 应用时间窗口过滤
                filtered_chunk = filtered_chunk[
                    (filtered_chunk[time_col] >= st_time) & 
                    (filtered_chunk[time_col] <= ed_time)
                ]
                
                if not filtered_chunk.empty:
                    chunk_anomalies = detection_func(filtered_chunk, **kwargs)
                    if chunk_anomalies:
                        all_anomalies.extend(chunk_anomalies)
        except Exception as e:
            logger.error(f"处理文件 {file_path} 失败: {e}")
        
        # 去重
        if all_anomalies:
            return [dict(t) for t in {frozenset(d.items()) for d in all_anomalies}]
        return []

    def detect_metric_anomalies(self, df: pd.DataFrame, metric_name: str) -> List[Dict]:
        """检测指标异常。"""
        anomalies = []
        value_col = 'value'
        
        if value_col not in df.columns:
            return []
        
        values = pd.to_numeric(df[value_col], errors='coerce').dropna()
        if len(values) < 5:
            return []
        
        mean, std = values.mean(), values.std()
        if std < 1e-6:
            return []
        
        z_scores = np.abs((values - mean) / std)
        is_anomaly = z_scores > 2.0
        
        if is_anomaly.any():
            action = 'spikes' if values[is_anomaly].mean() > mean else 'dips'
            category = self._map_metric_to_category(metric_name)
            index = self._get_metric_index(metric_name, category)
            
            if category:
                anomalies.append({
                    'category': category,
                    'index': index,
                    'action': action
                })
        
        return anomalies

    def detect_log_anomalies(self, df: pd.DataFrame) -> List[Dict]:
        """检测日志异常。"""
        # RQ3数据集中日志的文本内容在'message'列中
        text_col = 'message'
        if text_col not in df.columns:
            return []
        
        anomalies = []
        messages = df[text_col].dropna().astype(str)
        
        for pattern, index in self.LOG_PATTERNS.items():
            if messages.str.contains(pattern, case=False, na=False).any():
                anomalies.append({
                    'category': 'pod',
                    'index': index,
                    'action': 'match'
                })
        
        return anomalies

    def detect_trace_anomalies(self, df: pd.DataFrame) -> List[Dict]:
        """检测追踪异常。"""
        anomalies = []
        
        # 检查状态码
        if 'status_code' in df.columns:
            error_traces = df[pd.to_numeric(df['status_code'], errors='coerce') != 0]
            if not error_traces.empty:
                anomalies.append({
                    'category': 'onehop',
                    'index': 1,
                    'action': 'error'
                })
        
        # 检查延迟（RQ3数据集中通过st_time和ed_time计算）
        if 'st_time' in df.columns and 'ed_time' in df.columns:
            durations = pd.to_numeric(df['ed_time'], errors='coerce') - \
                       pd.to_numeric(df['st_time'], errors='coerce')
            durations = durations.dropna()
            
            if len(durations) > 0:
                latency_threshold = 1.5  # 1.5秒
                if (durations > latency_threshold).any():
                    anomalies.append({
                        'category': 'onehop',
                        'index': 0,
                        'action': 'latency'
                    })
        
        return anomalies

    def _map_metric_to_category(self, metric_name: str) -> Optional[str]:
        """将指标名称映射到类别。"""
        metric_name_lower = metric_name.lower()
        for category, config in self.METRIC_CATEGORIES.items():
            if any(keyword in metric_name_lower for keyword in config['keywords']):
                return category
        return None

    def _get_metric_index(self, metric_name: str, category: Optional[str]) -> int:
        """获取指标索引。"""
        if category and category in self.METRIC_CATEGORIES:
            indices = self.METRIC_CATEGORIES[category]['indices']
            return indices[hash(metric_name) % len(indices)]
        return 0

    def _organize_anomalies(self, anomalies: List[Dict]) -> Dict:
        """组织异常数据。"""
        organized = {}
        for anomaly in anomalies:
            category = anomaly.pop('category')
            if category not in organized:
                organized[category] = []
            organized[category].append({
                'index': anomaly['index'],
                'action': anomaly['action']
            })
        return organized

    def process_single_event(self, date_dir: Path, event: pd.Series, 
                           output_dir: Path, modes: Set[str]):
        """处理单个故障事件。"""
        st_time, ed_time = event['st_time'], event['ed_time']
        true_label = event['anomaly_type']
        
        fingerprint = {
            'groundtruth': true_label,
            'anomalies': {}
        }

        # 处理指标数据
        if 'metric' in modes:
            metric_dir = date_dir / 'metric'
            metric_anomalies = []
            
            if metric_dir.is_dir():
                for metric_file in metric_dir.glob('*.csv'):
                    metric_anomalies.extend(
                        self._process_file_with_time_filter(
                            metric_file, self.detect_metric_anomalies,
                            st_time, ed_time, time_unit='s',
                            metric_name=metric_file.stem
                        )
                    )
            
            if metric_anomalies:
                fingerprint['anomalies']['metrics'] = self._organize_anomalies(metric_anomalies)

        # 处理日志数据
        if 'log' in modes:
            log_file = date_dir / 'log' / 'log.csv'
            log_anomalies = []
            
            if log_file.exists():
                log_anomalies.extend(
                    self._process_file_with_time_filter(
                        log_file, self.detect_log_anomalies,
                        st_time, ed_time, time_unit='s'
                    )
                )
            
            if log_anomalies:
                fingerprint['anomalies']['logs'] = self._organize_anomalies(log_anomalies)
        
        # 处理追踪数据
        if 'trace' in modes:
            trace_file = date_dir / 'trace' / 'trace.csv'
            trace_anomalies = []
            
            if trace_file.exists():
                trace_anomalies.extend(
                    self._process_file_with_time_filter(
                        trace_file, self.detect_trace_anomalies,
                        st_time, ed_time, time_unit='s'
                    )
                )
            
            if trace_anomalies:
                fingerprint['anomalies']['traces'] = self._organize_anomalies(trace_anomalies)
        
        # 如果没有检测到任何异常，跳过
        if not fingerprint['anomalies']:
            logger.debug(f"事件 '{true_label}' 在窗口内未检测到任何 {modes} 异常，跳过生成。")
            return

        # 生成文件名
        service = event.get('service', 'unknown')
        instance = event.get('instance', 'unknown')
        date_str = event.get('date', date_dir.name)
        
        filename = f"{date_str}_{true_label}_{service}_{instance}_fingerprint.yaml"
        output_path = output_dir / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 保存指纹文件
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(fingerprint, f, default_flow_style=False, allow_unicode=True)


def main():
    parser = argparse.ArgumentParser(
        description="RQ3数据集到MicroCBR格式转换工具 (V7.0)"
    )
    parser.add_argument(
        "-i", "--input", type=Path, default=Path(DEFAULT_INPUT_DIR),
        help="RQ3数据集的根目录路径。"
    )
    parser.add_argument(
        "-o", "--output", type=Path, default=Path(DEFAULT_OUTPUT_DIR),
        help="生成的YAML指纹文件的输出目录。"
    )
    parser.add_argument(
        "--modes", type=str, default="metric,log,trace",
        help="指定要生成的指纹模态，以逗号分隔（metric/log/trace）。"
    )
    args = parser.parse_args()
    
    # 解析模态
    selected_modes = set(m.strip().lower() for m in args.modes.split(','))
    valid_modes = {'metric', 'log', 'trace'}
    if not selected_modes.issubset(valid_modes):
        logger.error(f"无效的模态: {selected_modes - valid_modes}。")
        return

    converter = DataToMicroCBRConverter()
    total_start_time = time.time()
    
    logger.info("=" * 50)
    logger.info(f"开始批量转换RQ3数据集 (模式: {selected_modes})...")
    logger.info(f"  - 输入目录: {args.input.resolve()}")
    logger.info(f"  - 输出目录: {args.output.resolve()}")
    logger.info("=" * 50)

    if not args.input.is_dir():
        logger.error(f"输入目录不存在: {args.input}")
        return

    # =================================================================================
    # [ 核心修改 2: 扫描场景目录，每个场景下有多个日期目录 ]
    # 支持两种模式：
    # 1. 输入是父目录，包含多个 aiops_scene* 子目录
    # 2. 输入本身就是单个场景目录
    # =================================================================================
    logger.info("扫描场景目录...")
    
    # 检查输入目录本身是否是场景目录
    if args.input.name.startswith('aiops_scene'):
        scene_dirs = [args.input]
        logger.info(f"直接处理场景目录: {args.input.name}")
    else:
        # 在输入目录下查找场景子目录
        scene_dirs = [d for d in args.input.iterdir() if d.is_dir() and d.name.startswith('aiops_scene')]
        
        if not scene_dirs:
            logger.warning(f"在 {args.input} 中未找到任何场景目录（aiops_scene*）。")
            return
        
        logger.info(f"找到 {len(scene_dirs)} 个场景目录")
    
    all_events_list = []
    
    # 遍历每个场景目录
    for scene_dir in tqdm(scene_dirs, desc="扫描场景"):
        # 遍历场景下的每个日期目录
        date_dirs = [d for d in scene_dir.iterdir() if d.is_dir()]
        
        for date_dir in date_dirs:
            gt_file = date_dir / 'groundtruth.csv'
            
            if not gt_file.exists():
                logger.debug(f"未找到 groundtruth 文件: {gt_file}")
                continue
            
            try:
                # 读取CSV格式的groundtruth
                df = pd.read_csv(gt_file)
                df['date_dir'] = date_dir
                all_events_list.append(df)
            except Exception as e:
                logger.error(f"处理 {gt_file} 失败: {e}")

    if not all_events_list:
        logger.warning("未能加载任何有效的故障事件。")
        return
    
    all_events_df = pd.concat(all_events_list, ignore_index=True)
    
    # =================================================================================
    # [ 核心修改 3: 应用ANOMALY_TYPE_MAPPING进行映射 ]
    # =================================================================================
    all_events_df['anomaly_type'] = all_events_df['anomaly_type'].apply(
        converter._map_failure_type_to_category
    )
    
    # 过滤掉无法映射的事件
    unmapped_count = all_events_df['anomaly_type'].isnull().sum()
    if unmapped_count > 0:
        logger.warning(
            f"{unmapped_count} 个故障事件因 'anomaly_type' 无法映射而被跳过。"
        )
        unmapped_examples = all_events_df[
            all_events_df['anomaly_type'].isnull()
        ]['anomaly_type'].unique()[:5]
        logger.warning(f"无法映射的 'anomaly_type' 示例: {list(unmapped_examples)}")
    
    all_events_df.dropna(subset=['anomaly_type'], inplace=True)
    
    # =================================================================================
    # [ 核心修改 4: 时间列处理 - RQ3数据集的时间格式不同 ]
    # =================================================================================
    # 转换st_time和ed_time（它们已经是datetime格式的字符串）
    all_events_df['st_time'] = pd.to_datetime(all_events_df['st_time'])
    all_events_df['ed_time'] = pd.to_datetime(all_events_df['ed_time'])
    
    logger.info(
        f"共找到 {len(all_events_df)} 个可处理的故障事件，"
        f"开始根据模式 {selected_modes} 生成指纹..."
    )

    tasks = [
        {'date_dir': row['date_dir'], 'event': row}
        for _, row in all_events_df.iterrows()
    ]

    for task in tqdm(tasks, desc=f"生成 {args.modes} 指纹"):
        converter.process_single_event(
            task['date_dir'], task['event'], args.output, selected_modes
        )
    
    total_duration = time.time() - total_start_time
    logger.info("=" * 50)
    logger.info("转换流程执行完毕！")
    logger.info(f"  - 总耗时: {total_duration:.2f} 秒")
    logger.info(f"  - 共处理事件数: {len(tasks)}")
    logger.info(f"  - 指纹文件已保存至: {args.output.resolve()}")
    logger.info("=" * 50)


if __name__ == "__main__":
    main()

# --- END OF FILE: data_converter_rq3.py (V7.0 - RQ3数据集适配版) ---