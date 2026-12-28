#!/usr/bin/env python3
# --- START OF FILE: converter_tt_adapter.py ---

"""
'tt' Dataset to MicroCBR Format Converter (V6.2 - TT Adapted)

核心功能:
- [核心适配] 完全重构以适配 'tt' 数据集的目录结构、文件 Schema 和 Ground Truth 格式。
- [映射集成] 内置了由 'auto_mapper_tt_adapter.py' 生成的、针对 'tt' 数据集的 ANOMALY_TYPE_MAPPING。
- 多模态支持: 沿用 V5/V6 的多模态生成能力 (--modes), 可为 'tt' 数据集生成 Metric, Log, Trace 指纹。
- Ground Truth 驱动: 正确解析 'tt' 数据集的 `groundtruth.csv`，包括其 datetime 字符串格式的时间戳。
- Schema 兼容:
    - 自动识别并使用 Metric/Log/Trace 文件中的 'timestamp' (float) 和 'value'/'message' 列。
    - 利用 Trace 文件中更精确的 'st_time' 和 'ed_time' 进行延迟分析。

使用方法:

# 为 'tt' 数据集生成完整的三模态指纹:
python3 converter_tt_adapter.py --input ./data/tt --output ./tt_fingerprints/

# 只生成 Metric 单模态指纹:
python3 converter_tt_adapter.py --input ./data/tt --output ./tt_metric_fingerprints/ --modes metric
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

# --- 全局配置 ---
CHUNK_SIZE = 500000
# _TT_ADAPT_: 更新默认输入/输出目录
DEFAULT_INPUT_DIR = "./data/tt/"
DEFAULT_OUTPUT_DIR = "./tt_fingerprints/"

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger(Path(__file__).stem)


class TTToMicroCBRConverter:
    """一个适配 'tt' 数据集的、多模态可配置的数据转换器。"""

    def __init__(self):
        # _TT_ADAPT_: [关键修改] 使用由 auto_mapper 生成的、针对 'tt' 数据集的映射
        self.ANOMALY_TYPE_MAPPING: Dict[str, str] = {
            'cpu_contention': 'pod',
            'exception': 'pod',
            'network_delay': 'pod',
            'return': 'pod',
        }
        
        self.METRIC_CATEGORIES: Dict[str, Dict[str, Any]] = {
            'cpu': {'keywords': ['cpu', 'core'], 'indices': [0, 1, 2, 3, 4]},
            'memory': {'keywords': ['memory', 'mem', 'ram'], 'indices': [0, 1, 2, 3, 5, 6, 7, 8]},
            'network': {'keywords': ['network', 'net', 'rx', 'tx', 'bandwidth', 'icmp', 'tcp', 'udp'], 'indices': [0, 1, 2, 3, 7, 11]},
            'io': {'keywords': ['disk', 'io', 'read', 'write', 'filesystem'], 'indices': [0, 1, 2, 5, 6]},
            'container': {'keywords': ['docker', 'container', 'pod'], 'indices': [0, 1, 2]},
        }
        
        # _TT_ADAPT_: 更新 LOG_PATTERNS 以匹配 'tt' 数据集的日志内容
        self.LOG_PATTERNS: Dict[str, int] = {
            'error': 1,
            'exception': 2,
            'failed': 3,
            'timeout': 4,
            'getTickets': 5, # 业务特定关键词
            'getRestTicketNumber': 6, # 业务特定关键词
            'connection refused': 7,
            'ioexception': 8
        }

    def _get_time_column(self, df: pd.DataFrame) -> Optional[str]:
        # 'tt' 数据集统一使用 'timestamp'
        if 'timestamp' in df.columns: return 'timestamp'
        return df.columns[0] if len(df.columns) > 0 else None

    def _process_file_with_time_filter(self, file_path: Path, detection_func: Callable, st_time, ed_time, **kwargs) -> List[Dict]:
        if not file_path.exists(): return []
        all_anomalies = []
        try:
            chunk_iterator = pd.read_csv(file_path, on_bad_lines='warn', chunksize=CHUNK_SIZE, low_memory=False)
            for chunk in chunk_iterator:
                time_col = self._get_time_column(chunk)
                if not time_col: continue
                # 'tt' 数据文件中的时间戳是 float Unix timestamp，'unit=s' 仍然适用
                if not pd.api.types.is_datetime64_any_dtype(chunk[time_col]):
                     chunk[time_col] = pd.to_datetime(chunk[time_col], unit='s', errors='coerce')
                
                filtered_chunk = chunk.dropna(subset=[time_col])
                filtered_chunk = filtered_chunk[(filtered_chunk[time_col] >= st_time) & (filtered_chunk[time_col] <= ed_time)]
                if not filtered_chunk.empty:
                    chunk_anomalies = detection_func(filtered_chunk, **kwargs)
                    if chunk_anomalies: all_anomalies.extend(chunk_anomalies)
        except Exception as e: logger.error(f"处理文件 {file_path} 失败: {e}")
        if all_anomalies: return [dict(t) for t in {frozenset(d.items()) for d in all_anomalies}]
        return []

    def detect_metric_anomalies(self, df: pd.DataFrame, metric_name: str) -> List[Dict]:
        anomalies = []
        try:
            # 'tt' 指标文件使用 'value' 列
            value_col = 'value'
            if value_col not in df.columns: return []
            values = pd.to_numeric(df[value_col], errors='coerce').dropna()
            if len(values) < 5: return []
            mean, std = values.mean(), values.std()
            if std < 1e-6: return []
            z_scores = np.abs((values - mean) / std)
            is_anomaly = z_scores > 4# 使用 2.5 倍标准差作为阈值
            if is_anomaly.any():
                action = 'spikes' if values[is_anomaly].mean() > mean else 'dips'
                category = self._map_metric_to_category(metric_name)
                index = self._get_metric_index(metric_name, category)
                if category: anomalies.append({'category': category, 'index': index, 'action': action})
        except Exception as e: logger.warning(f"处理指标 '{metric_name}' 时出错: {e}")
        return anomalies

    def detect_log_anomalies(self, df: pd.DataFrame) -> List[Dict]:
        # 'tt' 日志文件使用 'message' 列
        text_col = 'message'
        if text_col not in df.columns: return []
        anomalies = []
        messages = df[text_col].dropna().astype(str)
        for pattern, index in self.LOG_PATTERNS.items():
            if messages.str.contains(pattern, case=False, na=False).any():
                anomalies.append({'category': 'pod', 'index': index, 'action': 'match'})
        return anomalies

    def detect_trace_anomalies(self, df: pd.DataFrame) -> List[Dict]:
        anomalies = []
        # 'tt' trace 文件有 status_code, 使用 '!= 0' 判断异常
        if 'status_code' in df.columns:
            error_traces = df[pd.to_numeric(df['status_code'], errors='coerce') != 0]
            if not error_traces.empty:
                anomalies.append({'category': 'onehop', 'index': 1, 'action': 'error'})

        # 'tt' trace 文件有精确的 st_time 和 ed_time, 直接用于计算延迟
        if 'st_time' in df.columns and 'ed_time' in df.columns:
            st = pd.to_numeric(df['st_time'], errors='coerce')
            ed = pd.to_numeric(df['ed_time'], errors='coerce')
            durations_ms = (ed - st).dropna() * 1000
            if len(durations_ms) > 5:
                latency_threshold_ms = durations_ms.quantile(0.95)
                if latency_threshold_ms > 1000: # 仅当95分位延迟超过1秒时才报告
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

    # def _organize_anomalies(self, anomalies: List[Dict]) -> Dict:
    #     organized = {}
    #     for anomaly in anomalies:
    #         category = anomaly.pop('category')
    #         if category not in organized: organized[category] = []
    #         organized[category].append({'index': anomaly['index'], 'action': anomaly['action']})
    #     return organized
    # =========================================================================
# [最终修复] 请用这个新函数替换掉您脚本中所有的旧版本
# =========================================================================
    def _organize_anomalies(self, anomalies: List[Dict]) -> Dict:
        """
        [最终版] 将扁平的异常列表组织成符合 "成功样本" 的两层嵌套结构。
        结构: anomalies -> modality -> sub_category -> [list]
        """
        # 初始化最终的字典结构
        organized = {
            'metrics': {},
            'logs': {},
            'traces': {}
        }

        for anomaly in anomalies:
            # e.g., 'cpu', 'pod', 'onehop'
            sub_category = anomaly.pop('category') 
            
            # 判断这个子类别属于哪个主模态
            if sub_category in self.METRIC_CATEGORIES:
                modality = 'metrics'
                # 如果 metrics -> cpu 子类别还不存在，则创建它
                if sub_category not in organized[modality]:
                    organized[modality][sub_category] = []
                organized[modality][sub_category].append(anomaly)

            elif sub_category == 'pod': # 日志的子类别是 'pod'
                modality = 'logs'
                if sub_category not in organized[modality]:
                    organized[modality][sub_category] = []
                organized[modality][sub_category].append(anomaly)

            elif sub_category == 'onehop': # 追踪的子类别是 'onehop'
                modality = 'traces'
                if sub_category not in organized[modality]:
                    organized[modality][sub_category] = []
                organized[modality][sub_category].append(anomaly)

        # 清理掉所有空的模态
        final_structure = {
            modality: sub_categories
            for modality, sub_categories in organized.items()
            if sub_categories
        }
            
        return final_structure
    def process_single_event(self, date_dir: Path, event: pd.Series, output_dir: Path, modes: Set[str], dropout_rate: float = 0.0):
        st_time, ed_time = event['st_time'], event['ed_time']
        raw_anomaly_type = event['anomaly_type']
        true_label = self.ANOMALY_TYPE_MAPPING.get(raw_anomaly_type)
        if not true_label:
            logger.debug(f"事件 '{raw_anomaly_type}' 在 MAPPING 中未找到映射，跳过。")
            return

        # 1. --- 数据收集阶段 ---
        # 将所有检测到的原始异常收集到一个扁平列表中
        all_raw_anomalies = []

        if 'metric' in modes:
            metric_dir = date_dir / 'metric'
            if metric_dir.is_dir():
                for metric_file in metric_dir.glob('*.csv'):
                    all_raw_anomalies.extend(
                        self._process_file_with_time_filter(metric_file, self.detect_metric_anomalies, st_time, ed_time, metric_name=metric_file.name)
                    )
        if 'log' in modes:
            log_file = date_dir / 'log' / 'log.csv'
            all_raw_anomalies.extend(
                self._process_file_with_time_filter(log_file, self.detect_log_anomalies, st_time, ed_time)
            )
        if 'trace' in modes:
            trace_file = date_dir / 'trace' / 'trace.csv'
            all_raw_anomalies.extend(
                self._process_file_with_time_filter(trace_file, self.detect_trace_anomalies, st_time, ed_time)
            )
        
        # 2. --- 随机丢失阶段 ---
        surviving_anomalies = []
        if dropout_rate > 0.0 and all_raw_anomalies:
            import random
            logger.debug(f"应用 {dropout_rate*100:.0f}% 的特征丢失率...")
            for feature in all_raw_anomalies:
                if random.random() > dropout_rate:
                    surviving_anomalies.append(feature)
        else:
            surviving_anomalies = all_raw_anomalies

        # 3. --- 文件写入阶段 ---
        if not surviving_anomalies:
            logger.debug(f"事件 '{raw_anomaly_type}' 在窗口内或随机丢失后未检测到任何 {modes} 异常，跳过生成。")
            return

        # 使用最终正确的组织函数来构建 anomalies 字典
        organized_anomalies = self._organize_anomalies(surviving_anomalies)

        # 构建最终的、符合成功样本结构的 fingerprint
        fingerprint = {
            'groundtruth': true_label,
            'anomalies': organized_anomalies
        }

        instance = event.get('instance', 'unknown')
        filename = f"{date_dir.name}_{true_label}_{instance}_{event.name}_fingerprint.yaml"
        output_path = output_dir / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(fingerprint, f, default_flow_style=False, allow_unicode=True)

def main():
    # --- [核心修改 1/3] 添加 --dropout 命令行参数 ---
    parser = argparse.ArgumentParser(description="'tt' 数据集到 MicroCBR 格式转换工具 (V6.3 - Dropout Enabled)")
    parser.add_argument("-i", "--input", type=Path, default=Path(DEFAULT_INPUT_DIR), help="'tt' 数据集的根目录路径。")
    parser.add_argument("-o", "--output", type=Path, default=Path(DEFAULT_OUTPUT_DIR), help="生成的YAML指纹文件的输出目录。")
    parser.add_argument(
        "--modes", 
        type=str, 
        default="metric,log,trace", 
        help="指定要生成的指纹模态，以逗号分隔。可选值: metric, log, trace。"
    )
    parser.add_argument(
        "--dropout", 
        type=float, 
        default=0.0,
        help="异常特征的随机丢失率 (0.0 到 1.0 之间)。例如, 0.3 表示有 30%% 的概率丢弃每个检测到的异常特征。"
    )
    # --- [修改结束] ---

    args = parser.parse_args()
    
    selected_modes = set(m.strip().lower() for m in args.modes.split(','))
    valid_modes = {'metric', 'log', 'trace'}
    if not selected_modes.issubset(valid_modes):
        logger.error(f"无效的模态: {selected_modes - valid_modes}。请从 {valid_modes} 中选择。")
        return

    # --- [核心修改 2/3] 验证 dropout 参数的有效性 ---
    if not (0.0 <= args.dropout < 1.0):
        logger.error(f"无效的丢失率: {args.dropout}。值必须在 [0.0, 1.0) 范围内。")
        return
    # --- [修改结束] ---

    converter = TTToMicroCBRConverter()
    total_start_time = time.time()
    
    logger.info("="*50)
    # 更新日志，显示当前的 dropout 率
    logger.info(f"开始批量转换 'tt' 数据集 (模式: {selected_modes}, 丢失率: {args.dropout*100:.0f}%) ...")
    logger.info(f"  - 输入目录: {args.input.resolve()}")
    logger.info(f"  - 输出目录: {args.output.resolve()}")
    logger.info("="*50)

    if not args.input.is_dir():
        logger.error(f"输入目录不存在: {args.input}"); return

    all_events = []
    # 扫描 'tt' 的日期目录
    date_dirs = [d for d in args.input.iterdir() if d.is_dir() and d.name.startswith('2023-')]
    for date_dir in tqdm(date_dirs, desc="扫描Ground Truth"):
        gt_file = date_dir / "groundtruth.csv"
        if gt_file.exists():
            try:
                gt_df = pd.read_csv(gt_file)
                # 直接将 datetime 字符串转为 datetime 对象
                gt_df['st_time'] = pd.to_datetime(gt_df['st_time'])
                gt_df['ed_time'] = pd.to_datetime(gt_df['ed_time'])
                for index, event in gt_df.iterrows():
                    all_events.append({'date_dir': date_dir, 'event': event})
            except Exception as e:
                logger.error(f"处理 {gt_file} 失败: {e}")
    
    if not all_events:
        logger.warning("未找到任何有效的故障事件。请检查 groundtruth.csv 文件。"); return

    logger.info(f"共找到 {len(all_events)} 个故障事件，开始根据模式 {selected_modes} 生成指纹...")

    # --- [核心修改 3/3] 在主循环中传递 dropout_rate 参数 ---
    for task in tqdm(all_events, desc=f"生成 {args.modes} 指纹"):
        converter.process_single_event(
            task['date_dir'], 
            task['event'], 
            args.output, 
            selected_modes,
            dropout_rate=args.dropout # <--- 将命令行参数传递给处理函数
        )
    # --- [修改结束] ---
    
    total_duration = time.time() - total_start_time
    logger.info("="*50)
    logger.info("转换流程执行完毕！")
    logger.info(f"  - 总耗时: {total_duration:.2f} 秒")
    logger.info(f"  - 共处理事件数: {len(all_events)}")
    logger.info(f"  - 指纹文件已保存至: {args.output.resolve()}")
    logger.info("="*50)

if __name__ == "__main__":
    main()

# --- END OF FILE: converter_tt_adapter.py ---