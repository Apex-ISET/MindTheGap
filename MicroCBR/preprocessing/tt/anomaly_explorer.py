#!/usr/bin/env python3
# --- START OF FILE: auto_mapper_tt_adapter.py ---

"""
'tt' Dataset Anomaly Type Automatic Mapper (V3.1 - TT Adapted)

功能:
- **核心适配**: 完全兼容 'tt' 数据集的目录结构、文件格式和 Ground Truth Schema。
- **Ground Truth**: 正确解析 'tt' 的 `groundtruth.csv` 文件，包括其 datetime 字符串格式的时间戳。
- **Schema 兼容**:
    - 自动识别并使用 Metric/Log/Trace 文件中的 'timestamp' (float) 和 'value'/'message' 列。
    - [改进] 利用 Trace 文件中精确的 'st_time' 和 'ed_time' 进行更可靠的延迟分析。
- **科学性**: 使用更稳健的统计方法 (Median Absolute Deviation) 进行指标异常检测，以抵抗异常值自身的干扰。
- **透明度**: 自动为 'tt' 数据集的 `anomaly_type` 生成推荐的 `ANOMALY_TYPE_MAPPING` 字典及详细报告。

使用方法:
  python3 auto_mapper_tt_adapter.py --input ./data/tt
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
    """通过多源数据分析，为 'tt' 数据集自动生成 anomaly_type 到 MicroCBR 类别的映射。"""

    def __init__(self):
        # _TT_ADAPT_: 新增一个 ANOMALY_TYPE_MAPPING 以映射 'tt' 数据集的故障类型
        self.ANOMALY_TYPE_MAPPING: Dict[str, str] = {
            'return': 'pod',       # 'return' 通常意味着程序异常退出或返回错误码
            'exception': 'pod',    # 'exception' 明确指向程序级错误
            # 以下为其他常见类型的预映射，脚本会自动发现并映射所有类型
            'cpu_contention': 'stress',
            'network_delay': 'network',
            'memory_leak': 'stress',
            'disk_read_contention': 'io'
        }

        self.METRIC_CATEGORIES: Dict[str, List[str]] = {
            'stress': ['cpu', 'memory', 'mem', 'ram'],
            'io':     ['disk', 'io', 'read', 'write', 'filesystem'],
            'network':['network', 'net', 'rx', 'tx', 'icmp', 'tcp', 'udp'],
            'pod':    ['docker', 'container', 'pod'],
            'jvm':    ['jvm', 'java', 'heap', 'gc']
        }
        self.keyword_to_category_map = {kw: cat for cat, kws in self.METRIC_CATEGORIES.items() for kw in kws}
        
        # _TT_ADAPT_: 根据 'tt' 日志格式调整关键词证据
        self.LOG_EVIDENCE_MAPPING: Dict[str, Tuple[str, float]] = {
            'error': ('pod', 2.5),
            'exception': ('pod', 2.0),
            'failed': ('pod', 1.5),
            'timeout': ('network', 2.0),
            'connection refused': ('network', 2.5),
            'ioexception': ('io', 2.5),
            'disk space': ('io', 2.0),
        }
        self.TRACE_ERROR_SCORE = 2.0
        self.TRACE_LATENCY_SCORE = 1.5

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
                # 'tt' 数据集列名与 GAIA 兼容: timestamp, value
                df = pd.read_csv(metric_file, on_bad_lines='warn')
                time_col, value_col = 'timestamp', 'value'
                if time_col not in df.columns or value_col not in df.columns: continue

                baseline_df = df.head(BASELINE_ROWS)
                baseline_values = pd.to_numeric(baseline_df[value_col], errors='coerce').dropna()
                if len(baseline_values) < 20: continue
                
                # _TT_ADAPT_: [改进] 使用更稳健的统计量 (中位数和MAD) 代替均值和标准差
                baseline_median = baseline_values.median()
                baseline_mad = (baseline_values - baseline_median).abs().median()
                if baseline_mad < 1e-9: continue

                # 'tt' 时间戳是 float Unix timestamp, unit='s' 可正确处理
                df[time_col] = pd.to_datetime(df[time_col], unit='s', errors='coerce')
                window_df = df.dropna(subset=[time_col])
                window_df = window_df[(window_df[time_col] >= event['st_time']) & (window_df[time_col] <= event['ed_time'])]
                
                if not window_df.empty:
                    window_median = pd.to_numeric(window_df[value_col], errors='coerce').median()
                    if not pd.isna(window_median):
                        # 计算偏离中位数的程度 (以MAD为单位)
                        deviation = abs(window_median - baseline_median) / baseline_mad
                        scores[category] += max(0, deviation)
            except Exception as e:
                logger.warning(f"分析指标文件 {metric_file} 时出错: {e}")
                continue
        return scores

    def _analyze_logs_for_event(self, event: pd.Series, date_dir: Path) -> Dict[str, float]:
        scores = defaultdict(float)
        log_file = date_dir / 'log' / 'log.csv'
        if not log_file.exists(): return scores
        
        try:
            df = pd.read_csv(log_file, on_bad_lines='warn')
            # 'tt' 数据集列名与 GAIA 兼容: timestamp, message
            time_col, log_col = 'timestamp', 'message'
            if time_col not in df.columns or log_col not in df.columns: return scores

            df[time_col] = pd.to_datetime(df[time_col], unit='s', errors='coerce')
            window_df = df.dropna(subset=[time_col, log_col])
            window_df = window_df[(window_df[time_col] >= event['st_time']) & (window_df[time_col] <= event['ed_time'])]

            if not window_df.empty:
                log_text = " ".join(window_df[log_col].astype(str).tolist()).lower()
                for keyword, (category, score) in self.LOG_EVIDENCE_MAPPING.items():
                    if keyword in log_text: scores[category] += score
        except Exception as e:
            logger.warning(f"分析日志文件 {log_file} 时出错: {e}")
            return scores
        return scores
        
    def _analyze_traces_for_event(self, event: pd.Series, date_dir: Path) -> Dict[str, float]:
        scores = defaultdict(float)
        trace_file = date_dir / 'trace' / 'trace.csv'
        if not trace_file.exists(): return scores

        try:
            df = pd.read_csv(trace_file, on_bad_lines='warn')
            time_col = 'timestamp'
            if time_col not in df.columns: return scores
            
            df[time_col] = pd.to_datetime(df[time_col], unit='s', errors='coerce')
            window_df = df.dropna(subset=[time_col])
            window_df = window_df[(window_df[time_col] >= event['st_time']) & (window_df[time_col] <= event['ed_time'])]

            if not window_df.empty:
                # _TT_ADAPT_: 'tt' trace 状态码 0 为成功，非 0 为异常
                if 'status_code' in window_df.columns and (pd.to_numeric(window_df['status_code'], errors='coerce') != 0).any():
                    scores['network'] += self.TRACE_ERROR_SCORE
                
                # _TT_ADAPT_: [改进] 使用 'tt' trace 文件中更精确的 st_time 和 ed_time 计算延迟
                if 'st_time' in window_df.columns and 'ed_time' in window_df.columns:
                     st = pd.to_numeric(df['st_time'], errors='coerce')
                     ed = pd.to_numeric(df['ed_time'], errors='coerce')
                     baseline_duration_ms = (ed - st).dropna().quantile(0.5) * 1000 # 基线用整个文件的中位数延迟
                     
                     st_win = pd.to_numeric(window_df['st_time'], errors='coerce')
                     ed_win = pd.to_numeric(window_df['ed_time'], errors='coerce')
                     window_duration_ms = (ed_win - st_win).dropna().quantile(0.5) * 1000 # 窗口内用中位数延迟
                     
                     if not (pd.isna(baseline_duration_ms) or pd.isna(window_duration_ms)) and window_duration_ms > baseline_duration_ms * 2:
                         scores['network'] += self.TRACE_LATENCY_SCORE
        except Exception as e:
            logger.warning(f"分析追踪文件 {trace_file} 时出错: {e}")
            return scores
        return scores

    def run_analysis(self, input_dir: Path):
        logger.info("第一步: 扫描所有 groundtruth.csv 文件...")
        # _TT_ADAPT_: 调整 ground truth 查找逻辑，直接在日期目录下查找
        all_gt_files = []
        date_dirs = [d for d in input_dir.iterdir() if d.is_dir() and d.name.startswith('2023-')]
        for date_dir in date_dirs:
            gt_file = date_dir / "groundtruth.csv"
            if gt_file.exists():
                all_gt_files.append(gt_file)
        
        if not all_gt_files:
            logger.error("在输入目录中未找到任何 groundtruth.csv 文件。"); return

        all_events_df = pd.concat([pd.read_csv(f).assign(date_dir=f.parent) for f in all_gt_files], ignore_index=True)
        
        # _TT_ADAPT_: [关键修改] 直接解析 groundtruth 中的 datetime 字符串，不再使用 unit='s'
        all_events_df['st_time'] = pd.to_datetime(all_events_df['st_time'])
        all_events_df['ed_time'] = pd.to_datetime(all_events_df['ed_time'])
        
        # _TT_ADAPT_: 'tt' 的 anomaly_type 字段是干净的，无需 strip
        # all_events_df['anomaly_type'] = all_events_df['anomaly_type'].str.strip('[]')
        
        unique_types = sorted(all_events_df['anomaly_type'].unique())
        logger.info(f"发现 {len(unique_types)} 种独特的 anomaly_type，开始进行多源证据分析...")

        final_mapping = {}
        analysis_report = {}

        # 使用 self.ANOMALY_TYPE_MAPPING 初始化，确保所有预定义类型都出现
        for key, value in self.ANOMALY_TYPE_MAPPING.items():
            if key in unique_types:
                final_mapping[key] = value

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
                # 如果没有证据，则使用预定义的映射（如果有），否则标记为 unknown
                best_category = self.ANOMALY_TYPE_MAPPING.get(target_type, "unknown")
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
        print("\n【推荐的 ANOMALY_TYPE_MAPPING 字典 (针对 'tt' 数据集)】\n您可以直接将下面的字典复制到您的下一个脚本中。\n")
        print("# --- START COPYING ---"); print("ANOMALY_TYPE_MAPPING: Dict[str, str] = {")
        for key, value in sorted(final_mapping.items()): print(f"    '{key}': '{value}',")
        print("}"); print("# --- END COPYING ---")
        print("\n" + "="*80); print("【详细分析报告 (多源证据拆解)】\n")
        print(yaml.dump(analysis_report, allow_unicode=True, default_flow_style=False, sort_keys=False)); print("="*80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="'tt' Dataset Anomaly Type Automatic Mapper (V3.1 - TT Adapted)")
    parser.add_argument("-i", "--input", type=Path, required=True, help="'tt' 数据集的根目录路径。")
    args = parser.parse_args()
    mapper = AnomalyAutoMapper()
    mapper.run_analysis(args.input)

# --- END OF FILE: auto_mapper_tt_adapter.py ---