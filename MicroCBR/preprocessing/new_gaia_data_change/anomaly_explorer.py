#  #!/usr/bin/env python3
# # --- START OF FILE: auto_mapper_final.py ---

# """
# GAIA Anomaly Type Automatic Mapper (V2.2 - Final, Enhanced & Compatible)

# 功能:
# - **完整性**: 同时分析 Metrics, Logs, 和 Traces 三种数据源，进行综合判断。
# - **自动化**: 自动扫描 GAIA 数据集，为每一种 `anomaly_type` 推断出最可能的根本原因类别。
# - **科学性**: 使用 Z-score 分析指标偏离度，并采用可配置的、基于证据的加权计分系统。
# - **透明度**: 输出可直接使用的 `ANOMALY_TYPE_MAPPING` 字典，并附上一份详细的分析报告，清晰展示每个决策背后的多源证据和得分。
# - **兼容性**: 确保在 Python 3.8, 3.9 及以上版本都能正常运行。
# - **调试增强**: 当文件读取或处理失败时，会打印详细的警告日志，而不是静默跳过。

# 使用方法:
#   python3 auto_mapper_final.py --input /path/to/GAIA
# """
# import argparse
# import logging
# import pandas as pd
# from pathlib import Path
# from collections import defaultdict
# import numpy as np
# import yaml
# from tqdm import tqdm
# from typing import Optional, Dict, List, Tuple

# # --- 配置 ---
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s')
# logger = logging.getLogger(Path(__file__).stem)
# BASELINE_ROWS = 50000

# class AnomalyAutoMapper:
#     """通过多源数据分析，自动生成 anomaly_type 到 MicroCBR 类别的映射。"""

#     def __init__(self):
#         # 1. 定义指标关键词到类别的映射
#         self.METRIC_CATEGORIES: Dict[str, List[str]] = {
#             'stress': ['cpu', 'memory', 'mem', 'ram'],
#             'io':     ['disk', 'io', 'read', 'write'],
#             'network':['network', 'net', 'rx', 'tx', 'icmp'],
#             'pod':    ['docker', 'container', 'pod'],
#             'jvm':    ['jvm', 'java', 'heap', 'gc']
#         }
#         self.keyword_to_category_map = {kw: cat for cat, kws in self.METRIC_CATEGORIES.items() for kw in kws}

#         # 2. 定义日志关键词证据及其对应的类别和“证据强度”（分数）
#         self.LOG_EVIDENCE_MAPPING: Dict[str, Tuple[str, float]] = {
#             'timeout': ('network', 2.0),
#             'connection refused': ('network', 2.5),
#             'port is already in use': ('pod', 1.5),
#             'failed to start': ('pod', 2.0),
#             'ioexception': ('io', 2.5),
#             'disk space': ('io', 2.0),
#         }
        
#         # 3. 定义追踪异常证据
#         self.TRACE_ERROR_SCORE = 2.0
#         self.TRACE_LATENCY_SCORE = 1.5

#     def _get_time_column(self, df: pd.DataFrame) -> Optional[str]:
#         for col in ['timestamp', 'st_time', 'time']:
#             if col in df.columns: return col
#         return df.columns[0] if len(df.columns) > 0 else None

#     def _map_metric_to_category(self, metric_name: str) -> Optional[str]:
#         for keyword, category in self.keyword_to_category_map.items():
#             if keyword in metric_name.lower(): return category
#         return None

#     def _analyze_metrics_for_event(self, event: pd.Series, date_dir: Path) -> Dict[str, float]:
#         scores = defaultdict(float)
#         metric_dir = date_dir / 'metric'
#         if not metric_dir.is_dir(): return scores

#         for metric_file in metric_dir.glob('*.csv'):
#             category = self._map_metric_to_category(metric_file.name)
#             if not category: continue
            
#             try:
#                 baseline_df = pd.read_csv(metric_file, on_bad_lines='warn', nrows=BASELINE_ROWS, usecols=[0, 1])
#                 value_col = baseline_df.columns[1]
#                 baseline_values = pd.to_numeric(baseline_df[value_col], errors='coerce').dropna()
#                 if len(baseline_values) < 20: continue
#                 baseline_mean, baseline_std = baseline_values.mean(), baseline_values.std()
#                 if baseline_std < 1e-9: continue

#                 df = pd.read_csv(metric_file, on_bad_lines='warn', usecols=[0, 1])
#                 time_col = df.columns[0]
#                 df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
#                 window_df = df[(df[time_col] >= event['st_time']) & (df[time_col] <= event['ed_time'])]
                
#                 if not window_df.empty:
#                     window_mean = pd.to_numeric(window_df[value_col], errors='coerce').mean()
#                     if not pd.isna(window_mean):
#                         z_score = (window_mean - baseline_mean) / baseline_std
#                         scores[category] += max(0, z_score)
#             except Exception as e:
#                 logger.warning(f"分析指标文件 {metric_file} 时出错，已跳过。错误: {e}")
#                 continue
#         return scores

#     def _analyze_logs_for_event(self, event: pd.Series, date_dir: Path) -> Dict[str, float]:
#         scores = defaultdict(float)
#         log_file = date_dir / 'log' / 'log.csv'
#         if not log_file.exists(): return scores
        
#         try:
#             df = pd.read_csv(log_file, on_bad_lines='warn')
#             time_col = self._get_time_column(df)
#             if not time_col: return scores

#             df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
#             window_df = df.dropna(subset=[time_col])
#             window_df = window_df[(window_df[time_col] >= event['st_time']) & (window_df[time_col] <= event['ed_time'])]

#             if not window_df.empty:
#                 log_col = next((c for c in ['message', 'log'] if c in window_df.columns), window_df.columns[-1])
#                 log_text = " ".join(window_df[log_col].dropna().astype(str).tolist()).lower()
#                 for keyword, (category, score) in self.LOG_EVIDENCE_MAPPING.items():
#                     if keyword in log_text:
#                         scores[category] += score
#         except Exception as e:
#             logger.warning(f"分析日志文件 {log_file} 时出错，已跳过。错误: {e}")
#             return scores
#         return scores
        
#     def _analyze_traces_for_event(self, event: pd.Series, date_dir: Path) -> Dict[str, float]:
#         scores = defaultdict(float)
#         trace_file = date_dir / 'trace' / 'trace.csv'
#         if not trace_file.exists(): return scores

#         try:
#             df = pd.read_csv(trace_file, on_bad_lines='warn')
#             time_col = self._get_time_column(df)
#             if not time_col: return scores
            
#             df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
#             window_df = df.dropna(subset=[time_col])
#             window_df = window_df[(window_df[time_col] >= event['st_time']) & (window_df[time_col] <= event['ed_time'])]

#             if not window_df.empty:
#                 if 'status_code' in window_df.columns and (pd.to_numeric(window_df['status_code'], errors='coerce') >= 400).any():
#                     scores['network'] += self.TRACE_ERROR_SCORE
#                 if 'duration' in window_df.columns:
#                      baseline_duration = pd.to_numeric(df['duration'], errors='coerce').mean()
#                      window_duration = pd.to_numeric(window_df['duration'], errors='coerce').mean()
#                      if not (pd.isna(baseline_duration) or pd.isna(window_duration)) and window_duration > baseline_duration * 2:
#                          scores['network'] += self.TRACE_LATENCY_SCORE
#         except Exception as e:
#             logger.warning(f"分析追踪文件 {trace_file} 时出错，已跳过。错误: {e}")
#             return scores
#         return scores

#     def run_analysis(self, input_dir: Path):
#         logger.info("第一步: 扫描所有 groundtruth.csv 文件...")
#         all_gt_files = list(input_dir.rglob("groundtruth.csv"))
#         if not all_gt_files:
#             logger.error("在输入目录中未找到任何 groundtruth.csv 文件。"); return

#         all_events_list = []
#         for f in all_gt_files:
#             try:
#                 df = pd.read_csv(f)
#                 df['date_dir'] = f.parent
#                 all_events_list.append(df)
#             except Exception as e:
#                 logger.warning(f"无法读取或解析 {f}，已跳过。错误: {e}")
                
#         if not all_events_list:
#              logger.error("所有 groundtruth.csv 文件均无法解析。"); return

#         all_events_df = pd.concat(all_events_list, ignore_index=True)
#         all_events_df['st_time'] = pd.to_datetime(all_events_df['st_time'])
#         all_events_df['ed_time'] = pd.to_datetime(all_events_df['ed_time'])
#         all_events_df['anomaly_type'] = all_events_df['anomaly_type'].str.strip('[]')
        
#         unique_types = sorted(all_events_df['anomaly_type'].unique())
#         logger.info(f"发现 {len(unique_types)} 种独特的 anomaly_type，开始进行多源证据分析...")

#         final_mapping = {}
#         analysis_report = {}

#         for target_type in tqdm(unique_types, desc="自动化分析中"):
#             events_for_type = all_events_df[all_events_df['anomaly_type'] == target_type]
#             total_scores = defaultdict(float)
#             evidence_details = defaultdict(lambda: defaultdict(float))
            
#             for _, event in events_for_type.iterrows():
#                 metric_scores = self._analyze_metrics_for_event(event, event['date_dir'])
#                 log_scores = self._analyze_logs_for_event(event, event['date_dir'])
#                 trace_scores = self._analyze_traces_for_event(event, event['date_dir'])
                
#                 for cat, score in metric_scores.items(): total_scores[cat] += score; evidence_details[cat]['metric_score'] += score
#                 for cat, score in log_scores.items(): total_scores[cat] += score; evidence_details[cat]['log_score'] += score
#                 for cat, score in trace_scores.items(): total_scores[cat] += score; evidence_details[cat]['trace_score'] += score

#             if not total_scores:
#                 best_category = "unknown"
#             else:
#                 num_events = len(events_for_type)
#                 if num_events > 0:
#                     for cat in total_scores: total_scores[cat] /= num_events
#                     for cat in evidence_details:
#                         for evidence_type in evidence_details[cat]: evidence_details[cat][evidence_type] /= num_events
                
#                 best_category = max(total_scores, key=total_scores.get)

#             final_mapping[target_type] = best_category
#             analysis_report[target_type] = {
#                 "best_guess": best_category,
#                 "total_score": round(total_scores.get(best_category, 0), 2),
#                 "evidence_breakdown": {
#                     cat: {k: round(v, 2) for k, v in details.items()}
#                     for cat, details in sorted(evidence_details.items(), key=lambda item: total_scores[item[0]], reverse=True)
#                 }
#             }
        
#         self._present_results(final_mapping, analysis_report)

#     def _present_results(self, final_mapping: dict, analysis_report: dict):
#         print("\n" + "="*80)
#         logger.info("自动化分析完成！")
#         print("="*80)

#         print("\n【推荐的 ANOMALY_TYPE_MAPPING 字典】")
#         print("您可以直接将下面的字典复制到您的 `converter_final.py` 脚本中。\n")
#         print("# --- START COPYING ---")
#         print("ANOMALY_TYPE_MAPPING: Dict[str, str] = {")
#         for key, value in sorted(final_mapping.items()):
#             print(f"    '{key}': '{value}',")
#         print("}")
#         print("# --- END COPYING ---")

#         print("\n" + "="*80)
#         print("【详细分析报告 (多源证据拆解)】")
#         print("下面是每个决策背后的得分详情，展示了来自指标、日志和追踪的证据贡献。\n")
#         print(yaml.dump(analysis_report, allow_unicode=True, default_flow_style=False, sort_keys=False))
#         print("="*80)


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="GAIA Anomaly Type Automatic Mapper (V2.2 - Final, Enhanced & Compatible)")
#     parser.add_argument("-i", "--input", type=Path, required=True, help="GAIA数据集的根目录路径。")
#     args = parser.parse_args()

#     mapper = AnomalyAutoMapper()
#     mapper.run_analysis(args.input)

# # --- END OF FILE: auto_mapper_final.py ---
#!/usr/bin/env python3
# --- START OF FILE: auto_mapper_final_fixed.py ---

"""
GAIA Anomaly Type Automatic Mapper (V2.3 - Timestamp Fix & Final)

功能:
- **核心修复**: 正确处理 GAIA 数据集中的 Unix 时间戳 (秒)，解决了时间窗口不重叠的问题。
- **完整性**: 同时分析 Metrics, Logs, 和 Traces 三种数据源，进行综合判断。
- **自动化**: 自动扫描 GAIA 数据集，为每一种 `anomaly_type` 推断出最可能的根本原因类别。
- **科学性**: 使用 Z-score 分析指标偏离度，并采用可配置的、基于证据的加权计分系统。
- **透明度**: 输出可直接使用的 `ANOMALY_TYPE_MAPPING` 字典，并附上一份详细的分析报告。

使用方法:
  python3 auto_mapper_final_fixed.py --input /path/to/GAIA
"""
import argparse
import logging
import pandas as pd
from pathlib import Path
from collections import defaultdict
import numpy as np
import yaml
from tqdm import tqdm
from typing import Optional, Dict, List, Tuple

# --- 配置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger(Path(__file__).stem)
BASELINE_ROWS = 50000

class AnomalyAutoMapper:
    """通过多源数据分析，自动生成 anomaly_type 到 MicroCBR 类别的映射。"""

    def __init__(self):
        self.METRIC_CATEGORIES: Dict[str, List[str]] = {
            'stress': ['cpu', 'memory', 'mem', 'ram'],
            'io':     ['disk', 'io', 'read', 'write'],
            'network':['network', 'net', 'rx', 'tx', 'icmp'],
            'pod':    ['docker', 'container', 'pod'],
            'jvm':    ['jvm', 'java', 'heap', 'gc']
        }
        self.keyword_to_category_map = {kw: cat for cat, kws in self.METRIC_CATEGORIES.items() for kw in kws}
        self.LOG_EVIDENCE_MAPPING: Dict[str, Tuple[str, float]] = {
            'timeout': ('network', 2.0), 'connection refused': ('network', 2.5),
            'port is already in use': ('pod', 1.5), 'failed to start': ('pod', 2.0),
            'ioexception': ('io', 2.5), 'disk space': ('io', 2.0),
        }
        self.TRACE_ERROR_SCORE = 2.0
        self.TRACE_LATENCY_SCORE = 1.5

    def _get_time_column_and_unit(self, df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
        # 诊断报告显示，所有时间戳列都叫 'timestamp' 并且是Unix秒
        if 'timestamp' in df.columns:
            # 检查是否是数字类型
            if pd.api.types.is_numeric_dtype(df['timestamp']):
                 return 'timestamp', 's' # <--- [核心修复] 返回单位 's'
        
        # 保留备用逻辑
        for col in ['st_time', 'time']:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                return col, 's'
        
        # 如果没有数字时间戳，则寻找日期字符串
        if 'date' in df.columns:
            return 'date', None # 无需单位

        return None, None

    def _map_metric_to_category(self, metric_name: str) -> Optional[str]:
        for keyword, category in self.keyword_to_category_map.items():
            if keyword in metric_name.lower(): return category
        return None

    def _analyze_metrics_for_event(self, event: pd.Series, date_dir: Path) -> Dict[str, float]:
        scores = defaultdict(float)
        metric_dir = date_dir / 'metric'
        if not metric_dir.is_dir(): return scores

        for metric_file in metric_dir.glob('*.csv'):
            category = self._map_metric_to_category(metric_file.name)
            if not category: continue
            
            try:
                # 诊断报告显示指标文件时间戳列名为 'timestamp'
                df = pd.read_csv(metric_file, on_bad_lines='warn')
                time_col = 'timestamp'
                if time_col not in df.columns: continue

                baseline_df = df.head(BASELINE_ROWS)
                value_col = 'value'
                baseline_values = pd.to_numeric(baseline_df[value_col], errors='coerce').dropna()
                if len(baseline_values) < 20: continue
                baseline_mean, baseline_std = baseline_values.mean(), baseline_values.std()
                if baseline_std < 1e-9: continue

                # <--- [核心修复] 使用 unit='s' 来正确解析Unix时间戳 ---
                df[time_col] = pd.to_datetime(df[time_col], unit='s', errors='coerce')
                window_df = df[(df[time_col] >= event['st_time']) & (df[time_col] <= event['ed_time'])]
                
                if not window_df.empty:
                    window_mean = pd.to_numeric(window_df[value_col], errors='coerce').mean()
                    if not pd.isna(window_mean):
                        z_score = (window_mean - baseline_mean) / baseline_std
                        scores[category] += max(0, z_score)
            except Exception as e:
                logger.warning(f"分析指标文件 {metric_file} 时出错，已跳过。错误: {e}")
                continue
        return scores

    def _analyze_logs_for_event(self, event: pd.Series, date_dir: Path) -> Dict[str, float]:
        scores = defaultdict(float)
        log_file = date_dir / 'log' / 'log.csv'
        if not log_file.exists(): return scores
        
        try:
            df = pd.read_csv(log_file, on_bad_lines='warn')
            # 诊断报告显示日志文件也有 'timestamp' 列
            time_col = 'timestamp'
            if time_col not in df.columns: return scores

            # <--- [核心修复] 使用 unit='s' 来正确解析Unix时间戳 ---
            df[time_col] = pd.to_datetime(df[time_col], unit='s', errors='coerce')
            window_df = df.dropna(subset=[time_col])
            window_df = window_df[(window_df[time_col] >= event['st_time']) & (window_df[time_col] <= event['ed_time'])]

            if not window_df.empty:
                log_col = 'message'
                log_text = " ".join(window_df[log_col].dropna().astype(str).tolist()).lower()
                for keyword, (category, score) in self.LOG_EVIDENCE_MAPPING.items():
                    if keyword in log_text: scores[category] += score
        except Exception as e:
            logger.warning(f"分析日志文件 {log_file} 时出错，已跳过。错误: {e}")
            return scores
        return scores
        
    def _analyze_traces_for_event(self, event: pd.Series, date_dir: Path) -> Dict[str, float]:
        scores = defaultdict(float)
        trace_file = date_dir / 'trace' / 'trace.csv'
        if not trace_file.exists(): return scores

        try:
            df = pd.read_csv(trace_file, on_bad_lines='warn')
            # 诊断报告显示追踪文件也有 'timestamp' 列
            time_col = 'timestamp'
            if time_col not in df.columns: return scores
            
            # <--- [核心修复] 使用 unit='s' 来正确解析Unix时间戳 ---
            df[time_col] = pd.to_datetime(df[time_col], unit='s', errors='coerce')
            window_df = df.dropna(subset=[time_col])
            window_df = window_df[(window_df[time_col] >= event['st_time']) & (window_df[time_col] <= event['ed_time'])]

            if not window_df.empty:
                if 'status_code' in window_df.columns and (pd.to_numeric(window_df['status_code'], errors='coerce') >= 400).any():
                    scores['network'] += self.TRACE_ERROR_SCORE
                if 'duration' in window_df.columns:
                     baseline_duration = pd.to_numeric(df['duration'], errors='coerce').mean()
                     window_duration = pd.to_numeric(window_df['duration'], errors='coerce').mean()
                     if not (pd.isna(baseline_duration) or pd.isna(window_duration)) and window_duration > baseline_duration * 2:
                         scores['network'] += self.TRACE_LATENCY_SCORE
        except Exception as e:
            logger.warning(f"分析追踪文件 {trace_file} 时出错，已跳过。错误: {e}")
            return scores
        return scores

    def run_analysis(self, input_dir: Path):
        logger.info("第一步: 扫描所有 groundtruth.csv 文件...")
        all_gt_files = list(input_dir.rglob("groundtruth.csv"))
        if not all_gt_files:
            logger.error("在输入目录中未找到任何 groundtruth.csv 文件。"); return

        all_events_df = pd.concat([pd.read_csv(f).assign(date_dir=f.parent) for f in all_gt_files], ignore_index=True)
        all_events_df['st_time'] = pd.to_datetime(all_events_df['st_time'])
        all_events_df['ed_time'] = pd.to_datetime(all_events_df['ed_time'])
        all_events_df['anomaly_type'] = all_events_df['anomaly_type'].str.strip('[]')
        
        unique_types = sorted(all_events_df['anomaly_type'].unique())
        logger.info(f"发现 {len(unique_types)} 种独特的 anomaly_type，开始进行多源证据分析...")

        final_mapping = {}
        analysis_report = {}

        for target_type in tqdm(unique_types, desc="自动化分析中"):
            events_for_type = all_events_df[all_events_df['anomaly_type'] == target_type]
            total_scores = defaultdict(float); evidence_details = defaultdict(lambda: defaultdict(float))
            
            for _, event in events_for_type.iterrows():
                metric_scores = self._analyze_metrics_for_event(event, event['date_dir'])
                log_scores = self._analyze_logs_for_event(event, event['date_dir'])
                trace_scores = self._analyze_traces_for_event(event, event['date_dir'])
                
                for cat, score in metric_scores.items(): total_scores[cat] += score; evidence_details[cat]['metric_score'] += score
                for cat, score in log_scores.items(): total_scores[cat] += score; evidence_details[cat]['log_score'] += score
                for cat, score in trace_scores.items(): total_scores[cat] += score; evidence_details[cat]['trace_score'] += score

            if not total_scores: best_category = "unknown"
            else:
                num_events = len(events_for_type);
                if num_events > 0:
                    for cat in total_scores: total_scores[cat] /= num_events
                    for cat in evidence_details:
                        for evidence_type in evidence_details[cat]: evidence_details[cat][evidence_type] /= num_events
                best_category = max(total_scores, key=total_scores.get)

            final_mapping[target_type] = best_category
            analysis_report[target_type] = {
                "best_guess": best_category,
                "total_score": round(total_scores.get(best_category, 0), 2),
                "evidence_breakdown": {
                    cat: {k: round(v, 2) for k, v in details.items()}
                    for cat, details in sorted(evidence_details.items(), key=lambda item: total_scores[item[0]], reverse=True)
                }
            }
        
        self._present_results(final_mapping, analysis_report)

    def _present_results(self, final_mapping: dict, analysis_report: dict):
        print("\n" + "="*80); logger.info("自动化分析完成！"); print("="*80)
        print("\n【推荐的 ANOMALY_TYPE_MAPPING 字典】\n您可以直接将下面的字典复制到您的 `converter_final.py` 脚本中。\n")
        print("# --- START COPYING ---"); print("ANOMALY_TYPE_MAPPING: Dict[str, str] = {")
        for key, value in sorted(final_mapping.items()): print(f"    '{key}': '{value}',")
        print("}"); print("# --- END COPYING ---")
        print("\n" + "="*80); print("【详细分析报告 (多源证据拆解)】\n下面是每个决策背后的得分详情，展示了来自指标、日志和追踪的证据贡献。\n")
        print(yaml.dump(analysis_report, allow_unicode=True, default_flow_style=False, sort_keys=False)); print("="*80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="gaia Anomaly Type Automatic Mapper (V2.3 - Timestamp Fix & Final)")
    parser.add_argument("-i", "--input", type=Path, required=True, help="gaia 数据集的根目录路径。")
    args = parser.parse_args()
    mapper = AnomalyAutoMapper()
    mapper.run_analysis(args.input)