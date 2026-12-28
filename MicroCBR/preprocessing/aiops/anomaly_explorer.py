 #!/usr/bin/env python3
# --- START OF FILE: anomaly_explorer.py ---

"""
AIOpsData22 Anomaly Explorer & Mapper (V3.3 - Final Adaptation)

功能:
- **诊断模式**: 通过 `--diagnose` 标志安全地检查 groundtruth 文件格式。
- **最终适配**:
    - 正确处理 `failure_type` 作为故障类型的来源列。
    - 能够直接使用已自动解析为 datetime 对象的 `timestamp` 列。
    - 沿用时间窗口逻辑处理瞬时故障。
- **模态控制**: 保留了通过 `--modalities` 选择数据源的灵活性。

使用方法:
  # 1. (已完成) 运行诊断
  # python3 anomaly_explorer.py --input /path/to/AIOpsData22 --diagnose

  # 2. 运行完整分析
  python3 anomaly_explorer.py --input /path/to/AIOpsData22
"""
import argparse
import logging
import pandas as pd
from pathlib import Path
from collections import defaultdict
import yaml
from tqdm import tqdm
from typing import Optional, Dict, List, Tuple

# --- 配置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger(Path(__file__).stem)
BASELINE_ROWS = 50000

class AnomalyAutoMapper:
    # ... __init__ 和 _analyze_* 等函数与上一版完全相同，无需修改 ...
    def __init__(self):
        self.METRIC_CATEGORIES: Dict[str, List[str]] = {
            'stress': ['cpu', 'memory', 'mem', 'ram'], 'io': ['disk', 'io', 'read', 'write', 'filesystem'],
            'network':['network', 'net', 'rx', 'tx', 'icmp', 'tcp', 'udp', 'socket'],
            'pod': ['docker', 'container', 'pod'], 'jvm': ['jvm', 'java', 'heap', 'gc']
        }
        self.keyword_to_category_map = {kw: cat for cat, kws in self.METRIC_CATEGORIES.items() for kw in kws}
        self.LOG_EVIDENCE_MAPPING: Dict[str, Tuple[str, float]] = {
            'timeout': ('network', 2.0), 'connection refused': ('network', 2.5),
            'failed': ('pod', 1.5), 'error': ('pod', 1.0),
            'ioexception': ('io', 2.5), 'disk space': ('io', 2.0), 'exception': ('pod', 1.0)
        }
        self.TRACE_ERROR_SCORE = 2.0
        self.TRACE_LATENCY_SCORE = 1.5

    def _map_metric_to_category(self, metric_name: str) -> Optional[str]:
        for keyword, category in self.keyword_to_category_map.items():
            if keyword in metric_name.lower(): return category
        return None

    def _analyze_metrics_for_event(self, event: pd.Series, date_dir: Path) -> Dict[str, float]:
        scores = defaultdict(float)
        metric_dir = date_dir / 'cloudbed' / 'metric'
        if not metric_dir.is_dir(): return scores
        for metric_file in metric_dir.rglob('*.csv'):
            category = self._map_metric_to_category(metric_file.name)
            if not category: continue
            try:
                df = pd.read_csv(metric_file, on_bad_lines='warn')
                time_col, value_col = 'timestamp', 'value'
                if time_col not in df.columns or value_col not in df.columns: continue
                baseline_df = df.head(BASELINE_ROWS)
                baseline_values = pd.to_numeric(baseline_df[value_col], errors='coerce').dropna()
                if len(baseline_values) < 20: continue
                baseline_mean, baseline_std = baseline_values.mean(), baseline_values.std()
                if baseline_std < 1e-9: continue
                df[time_col] = pd.to_datetime(df[time_col], unit='s', errors='coerce')
                window_df = df.dropna(subset=[time_col])
                window_df = window_df[(window_df[time_col] >= event['st_time']) & (window_df[time_col] <= event['ed_time'])]
                if not window_df.empty:
                    window_mean = pd.to_numeric(window_df[value_col], errors='coerce').mean()
                    if not pd.isna(window_mean):
                        z_score = (window_mean - baseline_mean) / baseline_std
                        scores[category] += max(0, abs(z_score))
            except Exception as e: logger.warning(f"分析指标文件 {metric_file} 时出错: {e}")
        return scores

    def _analyze_logs_for_event(self, event: pd.Series, date_dir: Path) -> Dict[str, float]:
        scores = defaultdict(float)
        log_dir = date_dir / 'cloudbed' / 'log'
        if not log_dir.is_dir(): return scores
        for log_file in log_dir.rglob('*.csv'):
            try:
                df = pd.read_csv(log_file, on_bad_lines='warn')
                time_col, log_col = 'timestamp', 'value'
                if time_col not in df.columns or log_col not in df.columns: continue
                df[time_col] = pd.to_datetime(df[time_col], unit='s', errors='coerce')
                window_df = df.dropna(subset=[time_col])
                window_df = window_df[(window_df[time_col] >= event['st_time']) & (window_df[time_col] <= event['ed_time'])]
                if not window_df.empty:
                    log_text = " ".join(window_df[log_col].dropna().astype(str).tolist()).lower()
                    for keyword, (category, score) in self.LOG_EVIDENCE_MAPPING.items():
                        if keyword in log_text: scores[category] += score
            except Exception as e: logger.warning(f"分析日志文件 {log_file} 时出错: {e}")
        return scores
        
    def _analyze_traces_for_event(self, event: pd.Series, date_dir: Path) -> Dict[str, float]:
        scores = defaultdict(float)
        trace_dir = date_dir / 'cloudbed' / 'trace'
        if not trace_dir.is_dir(): return scores
        for trace_file in trace_dir.rglob('*.csv'):
            try:
                df = pd.read_csv(trace_file, on_bad_lines='warn')
                time_col = 'timestamp'
                if time_col not in df.columns: continue
                df[time_col] = pd.to_datetime(df[time_col], unit='ms', errors='coerce')
                window_df = df.dropna(subset=[time_col])
                window_df = window_df[(window_df[time_col] >= event['st_time']) & (window_df[time_col] <= event['ed_time'])]
                if not window_df.empty:
                    if 'status_code' in window_df.columns and (pd.to_numeric(window_df['status_code'], errors='coerce') != 0).any():
                        scores['network'] += self.TRACE_ERROR_SCORE
                    if 'duration' in window_df.columns:
                         baseline_duration = pd.to_numeric(df['duration'], errors='coerce').quantile(0.5)
                         window_duration = pd.to_numeric(window_df['duration'], errors='coerce').quantile(0.5)
                         if not (pd.isna(baseline_duration) or pd.isna(window_duration)) and window_duration > baseline_duration * 2:
                             scores['network'] += self.TRACE_LATENCY_SCORE
            except Exception as e: logger.warning(f"分析追踪文件 {trace_file} 时出错: {e}")
        return scores
    
    def run_analysis(self, input_dir: Path, modalities: List[str], diagnose: bool = False):
        logger.info("第一步: 扫描所有 groundtruth 文件...")
        # 脚本现在只查找 JSON 文件，因为诊断报告已确认
        all_gt_files = list(input_dir.rglob("groundtruth*.json"))

        if not all_gt_files:
            logger.error("在输入目录中未找到任何 groundtruth*.json 文件。"); return
        
        logger.info(f"找到 {len(all_gt_files)} 个 groundtruth 文件 (类型: json)。")

        try:
            # _FINAL_ADAPTATION_: 读取JSON时，让Pandas自动转换日期
            all_events_df = pd.concat([pd.read_json(f, convert_dates=['timestamp']) for f in all_gt_files], ignore_index=True)
        except Exception as e:
            logger.error(f"加载 groundtruth 文件时出错: {e}")
            logger.error("请检查文件格式是否为有效的JSON。")
            return

        if diagnose:
            # ... 诊断逻辑保持不变，它已经很好地完成了任务 ...
            print("\n" + "="*80); logger.info("进入诊断模式：正在分析 Ground Truth 文件结构..."); print("="*80)
            print("\n【1. 发现的列名 (Columns)】"); print(list(all_events_df.columns))
            print("\n ACTION -> 请检查这些列名是否符合您的预期。\n          代码当前期望看到 'timestamp', 'failure_type' 等。")
            print("\n【2. 每列的数据类型 (Data Types)】"); print(all_events_df.dtypes)
            print("\n ACTION -> 请检查时间列是否已成功解析为 datetime64[ns]。")
            print("\n【3. 数据样本 (前5行)】"); print(all_events_df.head().to_string())
            print("\n ACTION -> 请查看数据内容，确认时间格式和异常类型的格式。")
            print("\n" + "="*80); logger.info("诊断报告生成完毕。脚本已退出。"); print("="*80)
            return

        # --- 如果不是诊断模式，则执行正常的分析流程 ---
        
        # _FINAL_ADAPTATION_: 基于诊断报告的最终修改
        # 1. 重命名 'failure_type' 为 'anomaly_type'
        all_events_df.rename(columns={'failure_type': 'anomaly_type'}, inplace=True)
        
        # 2. 将事件时间列命名为 'event_time' (因为 'timestamp' 已被自动解析)
        all_events_df.rename(columns={'timestamp': 'event_time'}, inplace=True)

        # 3. 创建时间窗口的逻辑保持不变，现在它直接操作 datetime 对象
        time_window = pd.Timedelta(minutes=5)
        all_events_df['st_time'] = all_events_df['event_time'] - time_window
        all_events_df['ed_time'] = all_events_df['event_time'] + time_window
        
        # 4. date_dir 的创建逻辑也保持不变
        all_events_df['date_dir'] = all_events_df.apply(
            lambda row: input_dir / row['event_time'].strftime('%Y-%m-%d'), axis=1
        )

        # --- 后续分析代码无需修改 ---
        unique_types = sorted(all_events_df['anomaly_type'].unique())
        
        logger.info(f"发现 {len(unique_types)} 种独特的 anomaly_type。")
        logger.info(f"分析将基于以下数据模态: {', '.join(modalities)}")

        final_mapping = {}
        analysis_report = {}

        for target_type in tqdm(unique_types, desc="自动化分析中"):
            events_for_type = all_events_df[all_events_df['anomaly_type'] == target_type]
            total_scores = defaultdict(float); evidence_details = defaultdict(lambda: defaultdict(float))
            
            for _, event in events_for_type.iterrows():
                if not event['date_dir'].exists():
                    logger.warning(f"跳过事件，因为找不到对应的数据目录: {event['date_dir']}")
                    continue
                metric_scores, log_scores, trace_scores = defaultdict(float), defaultdict(float), defaultdict(float)
                if 'metrics' in modalities: metric_scores = self._analyze_metrics_for_event(event, event['date_dir'])
                if 'logs' in modalities: log_scores = self._analyze_logs_for_event(event, event['date_dir'])
                if 'traces' in modalities: trace_scores = self._analyze_traces_for_event(event, event['date_dir'])
                for cat, score in metric_scores.items(): total_scores[cat] += score; evidence_details[cat]['metric_score'] += score
                for cat, score in log_scores.items(): total_scores[cat] += score; evidence_details[cat]['log_score'] += score
                for cat, score in trace_scores.items(): total_scores[cat] += score; evidence_details[cat]['trace_score'] += score
            if not total_scores: best_category = "unknown"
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
                    for cat, details in sorted(evidence_details.items(), key=lambda item: total_scores[item[0]], reverse=True)
                }
            }
        self._present_results(final_mapping, analysis_report)

    def _present_results(self, final_mapping: dict, analysis_report: dict):
        # ... (代码无变化) ...
        print("\n" + "="*80); logger.info("自动化分析完成！"); print("="*80)
        print("\n【推荐的 ANOMALY_TYPE_MAPPING 字典】\n");
        print("# --- START COPYING ---"); print("ANOMALY_TYPE_MAPPING: Dict[str, str] = {")
        for key, value in sorted(final_mapping.items()): print(f"    '{key}': '{value}',")
        print("}"); print("# --- END COPYING ---")
        print("\n" + "="*80); print("【详细分析报告 (多源证据拆解)】\n")
        print(yaml.dump(analysis_report, allow_unicode=True, default_flow_style=False, sort_keys=False)); print("="*80)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AIOpsData22 Anomaly Explorer & Mapper (V3.3 - Final Adaptation)")
    parser.add_argument("-i", "--input", type=Path, required=True, help="AIOpsData22 数据集的根目录路径。")
    parser.add_argument(
        "-m", "--modalities", nargs='+', choices=['metrics', 'logs', 'traces'],
        default=['metrics', 'logs', 'traces'],
        help="指定用于分析的数据模态。默认使用全部三种。"
    )
    parser.add_argument(
        "--diagnose", action="store_true",
        help="运行在诊断模式下，仅检查 groundtruth 文件格式并退出。"
    )
    args = parser.parse_args()
    mapper = AnomalyAutoMapper()
    mapper.run_analysis(args.input, args.modalities, args.diagnose)