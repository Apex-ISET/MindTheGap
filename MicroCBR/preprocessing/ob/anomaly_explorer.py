 #!/usr/bin/env python3
# --- START OF FILE: auto_mapper_ob_adapter.py (V1.1 - 时区修复版) ---

"""
OB 数据集 Anomaly Type 自动映射器 (V1.1 - 时区修复版)

核心功能:
- [时区修复] 解决了因时区不匹配导致的 'Invalid comparison' 错误，确保所有时间戳在 UTC 时区下进行比较。
- [完全重构] 针对 OB 数据集的独特目录结构、文件格式和数据 Schema 进行了全面适配。
- [Ground Truth 适配] 能够正确扫描并解析所有 *-fault_list.json 文件。
- [宽表指标分析] 能够处理包含多个指标列的宽表 Metric 文件。
- [嵌套日志解析] 能够解析日志文件中嵌套的 JSON 字符串。

使用方法:
  python3 auto_mapper_ob_adapter.py --input /path/to/ob_dataset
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
import json

# --- 配置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger(Path(__file__).stem)
BASELINE_ROWS = 1000

class AnomalyAutoMapper:
    """通过多源数据分析，自动生成 anomaly_type 到 MicroCBR 类别的映射 (已适配 OB 数据集)。"""

    def __init__(self):
        self.METRIC_CATEGORIES: Dict[str, List[str]] = {
            'stress': ['cpu', 'memory', 'mem', 'ram'],
            'io':     ['disk', 'io', 'read', 'write', 'syscall'],
            'network':['network', 'net', 'rx', 'tx', 'icmp', 'latency'],
        }
        self.metric_keyword_to_category_map = {kw: cat for cat, kws in self.METRIC_CATEGORIES.items() for kw in kws}
        self.LOG_EVIDENCE_MAPPING: Dict[str, Tuple[str, float]] = {
            'timeout': ('network', 2.0), 'connection refused': ('network', 2.5),
            'failed': ('pod', 1.5), 'error': ('pod', 1.0),
            'ioexception': ('io', 2.5), 'disk space': ('io', 2.0),
            'exception': ('pod', 1.0),
        }
        self.TRACE_ERROR_SCORE = 2.0
        self.TRACE_LATENCY_SCORE = 1.5

    def _map_metric_col_to_category(self, column_name: str) -> Optional[str]:
        col_lower = column_name.lower()
        for keyword, category in self.metric_keyword_to_category_map.items():
            if keyword in col_lower:
                return category
        return None

    def _analyze_metrics_for_event(self, event: pd.Series, date_dir: Path) -> Dict[str, float]:
        scores = defaultdict(float)
        metric_dir = date_dir / 'metric'
        if not metric_dir.is_dir(): return scores

        for metric_file in metric_dir.glob('*.csv'):
            try:
                df = pd.read_csv(metric_file, on_bad_lines='warn')
                time_col = 'TimeStamp'
                if time_col not in df.columns: continue
                
                # [时区修复] 将无时区的 Unix 时间戳转换为带 UTC 时区的时间对象
                df[time_col] = pd.to_datetime(df[time_col], unit='s', errors='coerce').dt.tz_localize('UTC')
                
                window_df = df.dropna(subset=[time_col])
                window_df = window_df[(window_df[time_col] >= event['st_time']) & (window_df[time_col] <= event['ed_time'])]
                if window_df.empty: continue

                for value_col in df.select_dtypes(include=np.number).columns:
                    if value_col == time_col: continue
                    category = self._map_metric_col_to_category(value_col)
                    if not category: continue

                    baseline_values = pd.to_numeric(df[value_col].head(BASELINE_ROWS), errors='coerce').dropna()
                    if len(baseline_values) < 20: continue
                    baseline_mean, baseline_std = baseline_values.mean(), baseline_values.std()
                    if baseline_std < 1e-9: continue

                    window_mean = pd.to_numeric(window_df[value_col], errors='coerce').mean()
                    if not pd.isna(window_mean):
                        z_score = abs((window_mean - baseline_mean) / baseline_std)
                        if z_score > 2.0:
                            scores[category] += z_score
            except Exception as e:
                logger.warning(f"分析指标文件 {metric_file} 时出错: {e}")
                continue
        return scores

    def _analyze_logs_for_event(self, event: pd.Series, date_dir: Path) -> Dict[str, float]:
        scores = defaultdict(float)
        log_dir = date_dir / 'log'
        if not log_dir.is_dir(): return scores

        for log_file in log_dir.glob('*.csv'):
            try:
                df = pd.read_csv(log_file, on_bad_lines='warn')
                time_col = 'Timestamp'
                if time_col not in df.columns: continue
                # 日志文件的时间字符串自带 'Z'，Pandas 会自动解析为 UTC，无需修改
                df[time_col] = pd.to_datetime(df[time_col], errors='coerce')

                window_df = df.dropna(subset=[time_col])
                window_df = window_df[(window_df[time_col] >= event['st_time']) & (window_df[time_col] <= event['ed_time'])]
                if window_df.empty: continue

                log_col = 'Log'
                if log_col not in window_df.columns: continue

                def extract_message(log_str: str) -> str:
                    try:
                        inner_json_str = json.loads(log_str).get("log", "{}")
                        return json.loads(inner_json_str).get("message", "")
                    except (json.JSONDecodeError, AttributeError):
                        return ""

                messages = window_df[log_col].dropna().apply(extract_message)
                log_text = " ".join(messages.tolist()).lower()
                
                for keyword, (category, score) in self.LOG_EVIDENCE_MAPPING.items():
                    if keyword in log_text:
                        scores[category] += score
            except Exception as e:
                logger.warning(f"分析日志文件 {log_file} 时出错: {e}")
                continue
        return scores
        
    def _analyze_traces_for_event(self, event: pd.Series, date_dir: Path) -> Dict[str, float]:
        scores = defaultdict(float)
        trace_dir = date_dir / 'trace'
        if not trace_dir.is_dir(): return scores

        for trace_file in trace_dir.glob('*.csv'):
            try:
                df = pd.read_csv(trace_file, on_bad_lines='warn')
                time_col = 'StartTimeUnixNano'
                if time_col not in df.columns: continue

                # [时区修复] 将无时区的 Unix 时间戳 (纳秒) 转换为带 UTC 时区的时间对象
                df[time_col] = pd.to_datetime(df[time_col], unit='ns', errors='coerce').dt.tz_localize('UTC')

                window_df = df.dropna(subset=[time_col])
                window_df = window_df[(window_df[time_col] >= event['st_time']) & (window_df[time_col] <= event['ed_time'])]
                if window_df.empty: continue

                if 'Duration' in window_df.columns:
                     baseline_duration_ms = pd.to_numeric(df['Duration'], errors='coerce').mean() / 1000
                     window_duration_ms = pd.to_numeric(window_df['Duration'], errors='coerce').mean() / 1000
                     if not (pd.isna(baseline_duration_ms) or pd.isna(window_duration_ms)) and window_duration_ms > baseline_duration_ms * 2:
                         scores['network'] += self.TRACE_LATENCY_SCORE
            except Exception as e:
                logger.warning(f"分析追踪文件 {trace_file} 时出错: {e}")
                continue
        return scores

    def _load_all_events(self, input_dir: Path) -> pd.DataFrame:
        all_json_files = list(input_dir.rglob("*-fault_list.json"))
        if not all_json_files:
            logger.error("在输入目录中未找到任何 *-fault_list.json 文件。")
            return pd.DataFrame()
            
        all_events = []
        for f in all_json_files:
            try:
                with open(f, "r", encoding='utf-8') as jf:
                    fault_dict = json.load(jf)
                    for hour, faults in fault_dict.items():
                        for fault in faults:
                            all_events.append({
                                "inject_timestamp": int(fault.get("inject_timestamp")),
                                "anomaly_type": fault.get("inject_type"),
                                "date_dir": f.parent,
                            })
            except Exception as e:
                logger.error(f"解析 ground truth 文件 {f} 失败: {e}")
        
        if not all_events: return pd.DataFrame()
        
        df = pd.DataFrame(all_events)
        
        # [时区修复] 在此处统一处理 ground truth 的时间戳，为其添加 UTC 时区
        event_time_naive = pd.to_datetime(df["inject_timestamp"], unit="s")
        event_time_aware = event_time_naive.dt.tz_localize('UTC')

        df["st_time"] = event_time_aware - pd.Timedelta(minutes=5)
        df["ed_time"] = event_time_aware + pd.Timedelta(minutes=5)
        
        return df

    def run_analysis(self, input_dir: Path):
        logger.info("第一步: 扫描所有 *-fault_list.json 文件...")
        all_events_df = self._load_all_events(input_dir)
        if all_events_df.empty:
            logger.error("未找到任何有效的注入事件。"); return

        unique_types = sorted(all_events_df['anomaly_type'].unique())
        logger.info(f"发现 {len(unique_types)} 种独特的 anomaly_type，开始进行多源证据分析...")

        final_mapping = {}
        analysis_report = {}

        inject_type_to_category = {
            'cpu_contention': 'stress', 'cpu_consumed': 'stress',
            'return': 'pod', 'exception': 'pod',
            'network_delay': 'network',
        }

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

            if not total_scores:
                best_category = inject_type_to_category.get(target_type, "unknown")
            else:
                num_events = len(events_for_type)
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
                    for cat, details in sorted(evidence_details.items(), key=lambda item: total_scores.get(item[0], 0), reverse=True)
                }
            }
        
        self._present_results(final_mapping, analysis_report)

    def _present_results(self, final_mapping: dict, analysis_report: dict):
        print("\n" + "="*80); logger.info("自动化分析完成！"); print("="*80)
        print("\n【推荐的 ANOMALY_TYPE_MAPPING 字典】\n")
        print("# --- START COPYING ---"); print("ANOMALY_TYPE_MAPPING: Dict[str, str] = {")
        for key, value in sorted(final_mapping.items()): print(f"    '{key}': '{value}',")
        print("}"); print("# --- END COPYING ---")
        print("\n" + "="*80); print("【详细分析报告 (多源证据拆解)】\n")
        print(yaml.dump(analysis_report, allow_unicode=True, default_flow_style=False, sort_keys=False)); print("="*80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OB 数据集 Anomaly Type 自动映射器 (V1.1 - 时区修复版)")
    parser.add_argument("-i", "--input", type=Path, required=True, help="OB 数据集的根目录路径。")
    args = parser.parse_args()
    mapper = AnomalyAutoMapper()
    mapper.run_analysis(args.input)

# --- END OF FILE: auto_mapper_ob_adapter.py (V1.1 - 时区修复版) ---