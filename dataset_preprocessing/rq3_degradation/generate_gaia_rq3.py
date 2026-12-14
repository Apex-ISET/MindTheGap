import os
import pandas as pd
import numpy as np
import shutil
from pathlib import Path
import random

# --- 1. 常量与参数定义 ---
SOURCE_BASE_DIR = Path(os.environ.get("DEGRADATION_SOURCE_DIR", "."))
TARGET_BASE_DIR = Path(os.environ.get("DEGRADATION_TARGET_DIR", "datasets/RQ3"))

SCENE1_NAME = "new_GAIA_scene1_network"
SCENE2_NAME = "new_GAIA_scene2_load"
SCENE3_NAME = "new_GAIA_scene3_storage"

# [参数定义部分与之前相同，此处省略以保持简洁]
# --- 场景1: 网络不稳定 ---
S1_LOG_LOSS_RATIO = 0.25
S1_LOG_TS_SHIFT_RATIO = 0.15
S1_LOG_TS_SHIFT_RANGE_SECS = (-30, 30)
S1_METRIC_LOSS_RATIO = 0.20
S1_METRIC_NOISE_RATIO = 0.10
S1_METRIC_NOISE_LEVEL_RANGE = (0.05, 0.15)
S1_TRACE_LOSS_RATIO = 0.30
S1_TRACE_LATENCY_SHIFT_RATIO = 0.20
S1_TRACE_LATENCY_SHIFT_RANGE_MS = (50, 200)
# --- 场景2: 系统高负载 ---
S2_LOG_OTHER_LEVEL_SAMPLE_RATIO = 0.10
S2_METRIC_DOWNSAMPLE_FACTOR = 3
S2_METRIC_TRUNCATE_RATIO = 0.05
S2_TRACE_SLOW_CALL_THRESHOLD_P = 0.95
S2_TRACE_FAST_CALL_SAMPLE_RATIO = 0.05
# --- 场景3: 存储与传输限制 ---
S3_LOG_MSG_TRUNCATE_LEN = 100
S3_LOG_TIME_WINDOW_RETAIN_RATIO = 0.70
S3_METRIC_AGG_WINDOW = '5min'
S3_METRIC_CHANGE_THRESHOLD = 0.10
S3_TRACE_ATTR_REDUCE_RATIO = 0.50


def robust_read_csv(file_path):
    try:
        return pd.read_csv(file_path)
    except (pd.errors.ParserError, FileNotFoundError) as e:
        print(f"    [警告] 读取文件 '{file_path}' 失败或文件不存在，已跳过。错误: {e}")
        return None
    except Exception as e:
        print(f"    [警告] 处理文件 '{file_path}' 时发生未知错误: {e}")
        return None

# --- 场景1 函数 (无修改) ---
def process_scene1_log(df):
    df = df.sample(frac=1 - S1_LOG_LOSS_RATIO)
    indices_to_shift = df.sample(frac=S1_LOG_TS_SHIFT_RATIO).index
    shifts = np.random.uniform(S1_LOG_TS_SHIFT_RANGE_SECS[0], S1_LOG_TS_SHIFT_RANGE_SECS[1], len(indices_to_shift))
    df.loc[indices_to_shift, 'timestamp'] += shifts
    return df

def process_scene1_metric(df):
    df = df.sample(frac=1 - S1_METRIC_LOSS_RATIO)
    indices_to_noise = df.sample(frac=S1_METRIC_NOISE_RATIO).index
    noise_levels = np.random.uniform(S1_METRIC_NOISE_LEVEL_RANGE[0], S1_METRIC_NOISE_LEVEL_RANGE[1], len(indices_to_noise))
    noise = np.random.normal(0, np.abs(df.loc[indices_to_noise, 'value'] * noise_levels))
    df.loc[indices_to_noise, 'value'] += noise
    return df

def process_scene1_trace(df):
    df = df.sample(frac=1 - S1_TRACE_LOSS_RATIO)
    indices_to_delay = df.sample(frac=S1_TRACE_LATENCY_SHIFT_RATIO).index
    delays = np.random.uniform(S1_TRACE_LATENCY_SHIFT_RANGE_MS[0] / 1000, S1_TRACE_LATENCY_SHIFT_RANGE_MS[1] / 1000, len(indices_to_delay))
    df.loc[indices_to_delay, 'ed_time'] += delays
    return df

# --- 场景2 函数 (无修改) ---
def process_scene2_log(df):
    error_logs = df[df['message'].str.contains(' \| ERROR \|', case=False, regex=True, na=False)]
    other_logs = df[~df['message'].str.contains(' \| ERROR \|', case=False, regex=True, na=False)]
    other_logs_sampled = other_logs.sample(frac=S2_LOG_OTHER_LEVEL_SAMPLE_RATIO)
    return pd.concat([error_logs, other_logs_sampled])

def process_scene2_metric(df):
    df_downsampled = df.groupby('cmdb_id').apply(lambda x: x.sort_values('timestamp').iloc[::S2_METRIC_DOWNSAMPLE_FACTOR]).reset_index(drop=True)
    if not df_downsampled.empty:
        p99_value = df['value'].quantile(0.99)
        indices_to_truncate = df_downsampled.sample(frac=S2_METRIC_TRUNCATE_RATIO).index
        df_downsampled.loc[indices_to_truncate, 'value'] = p99_value
    return df_downsampled

def process_scene2_trace(df):
    trace_durations = df.groupby('trace_id').agg(st_time=('st_time', 'min'), ed_time=('ed_time', 'max'))
    trace_durations['duration'] = trace_durations['ed_time'] - trace_durations['st_time']
    slow_call_threshold = trace_durations['duration'].quantile(S2_TRACE_SLOW_CALL_THRESHOLD_P)
    slow_trace_ids = trace_durations[trace_durations['duration'] > slow_call_threshold].index
    slow_traces = df[df['trace_id'].isin(slow_trace_ids)]
    fast_trace_ids = trace_durations[trace_durations['duration'] <= slow_call_threshold].index
    num_to_sample = int(len(fast_trace_ids) * S2_TRACE_FAST_CALL_SAMPLE_RATIO)
    if num_to_sample > 0:
        sampled_fast_ids = random.sample(list(fast_trace_ids), k=num_to_sample)
        fast_traces_sampled = df[df['trace_id'].isin(sampled_fast_ids)]
        return pd.concat([slow_traces, fast_traces_sampled])
    return slow_traces

# --- 场景3 函数 (已修正) ---
def process_scene3_log(df): # (此函数原本就是正确的，无需修改)
    df['message'] = df['message'].str.slice(0, S3_LOG_MSG_TRUNCATE_LEN)
    min_ts, max_ts = df['timestamp'].min(), df['timestamp'].max()
    if pd.notna(min_ts) and max_ts > min_ts:
        new_start_ts = min_ts + (max_ts - min_ts) * (1 - S3_LOG_TIME_WINDOW_RETAIN_RATIO)
        df = df[df['timestamp'] >= new_start_ts]
    return df

def process_scene3_metric(df):
    """
    修正版: 聚合时保留所有原始列，确保表头不变。
    """
    if df.empty: return df
    original_columns = df.columns.tolist()
    
    # 时间分辨率降级 (5分钟聚合)
    df['datetime'] = pd.to_datetime(df['timestamp'], unit='s')
    
    # 定义聚合规则：value取均值，其他列取第一个值
    agg_rules = {col: 'first' for col in original_columns if col != 'value'}
    agg_rules['value'] = 'mean'
    
    df_agg = df.groupby(['cmdb_id', pd.Grouper(key='datetime', freq=S3_METRIC_AGG_WINDOW)]).agg(agg_rules).reset_index(drop=True)
    
    if df_agg.empty: return df_agg

    # 仅保留变化幅度>10%的数据点
    df_agg['pct_change'] = df_agg.groupby('cmdb_id')['value'].pct_change().abs()
    df_filtered = df_agg[df_agg['pct_change'].isna() | (df_agg['pct_change'] > S3_METRIC_CHANGE_THRESHOLD)]
    
    # 返回前，删除临时列，并确保列顺序与原始文件一致
    return df_filtered[original_columns]

def process_scene3_trace(df):
    """
    修正版: 不删除列，而是将值设为空，确保表头不变。
    """
    # Span属性字段值清空50%
    optional_attrs = ['host_ip', 'url', 'status_code', 'message']
    attrs_to_nullify = random.sample(optional_attrs, k=int(len(optional_attrs) * S3_TRACE_ATTR_REDUCE_RATIO))
    for attr in attrs_to_nullify:
        if attr in df.columns:
            df[attr] = np.nan # 将值设为空
    
    # 仅保留根Span和叶子Span (此部分逻辑不变)
    root_spans = df[df['parent_id'].isna() | (df['parent_id'] == '0') | (df['parent_id'] == 0) | ~df['parent_id'].isin(df['span_id'])]
    span_ids = set(df['span_id'])
    parent_ids = set(df['parent_id'].dropna())
    leaf_span_ids = span_ids - parent_ids
    leaf_spans = df[df['span_id'].isin(leaf_span_ids)]
    
    return pd.concat([root_spans, leaf_spans]).drop_duplicates()

# --- 主函数 main() (无修改) ---
def main():
    """主执行函数"""
    print("--- 开始生成新版三场景数据质量降级数据集 (已修正表头问题) ---")

    target_s1_dir = TARGET_BASE_DIR / SCENE1_NAME
    target_s2_dir = TARGET_BASE_DIR / SCENE2_NAME
    target_s3_dir = TARGET_BASE_DIR / SCENE3_NAME
    
    target_s1_dir.mkdir(parents=True, exist_ok=True)
    target_s2_dir.mkdir(parents=True, exist_ok=True)
    target_s3_dir.mkdir(parents=True, exist_ok=True)

    day_dirs = [d for d in SOURCE_BASE_DIR.iterdir() if d.is_dir() and d.name.startswith('202')]

    for day_dir in sorted(day_dirs):
        date_str = day_dir.name
        print(f"\n--- 正在处理日期: {date_str} ---")

        for target_dir in [target_s1_dir, target_s2_dir, target_s3_dir]:
            (target_dir / date_str / 'log').mkdir(parents=True, exist_ok=True)
            (target_dir / date_str / 'metric').mkdir(parents=True, exist_ok=True)
            (target_dir / date_str / 'trace').mkdir(parents=True, exist_ok=True)
        
        source_gt = day_dir / 'groundtruth.csv'
        if source_gt.exists():
            shutil.copy2(source_gt, target_s1_dir / date_str / 'groundtruth.csv')
            shutil.copy2(source_gt, target_s2_dir / date_str / 'groundtruth.csv')
            shutil.copy2(source_gt, target_s3_dir / date_str / 'groundtruth.csv')
            print(f"[{date_str}] 已复制 groundtruth.csv")
            
        df_log = robust_read_csv(day_dir / 'log/log.csv')
        df_trace = robust_read_csv(day_dir / 'trace/trace.csv')
        metric_files = list((day_dir / 'metric').glob('*.csv'))

        print(f"[{date_str}] 正在生成场景 1 (网络不稳定)...")
        if df_log is not None: process_scene1_log(df_log.copy()).to_csv(target_s1_dir / date_str / 'log/log.csv', index=False)
        if df_trace is not None: process_scene1_trace(df_trace.copy()).to_csv(target_s1_dir / date_str / 'trace/trace.csv', index=False)
        for metric_file in metric_files:
            df_metric = robust_read_csv(metric_file)
            if df_metric is not None: process_scene1_metric(df_metric.copy()).to_csv(target_s1_dir / date_str / 'metric' / metric_file.name, index=False)

        print(f"[{date_str}] 正在生成场景 2 (系统高负载)...")
        if df_log is not None: process_scene2_log(df_log.copy()).to_csv(target_s2_dir / date_str / 'log/log.csv', index=False)
        if df_trace is not None: process_scene2_trace(df_trace.copy()).to_csv(target_s2_dir / date_str / 'trace/trace.csv', index=False)
        for metric_file in metric_files:
            df_metric = robust_read_csv(metric_file)
            if df_metric is not None: process_scene2_metric(df_metric.copy()).to_csv(target_s2_dir / date_str / 'metric' / metric_file.name, index=False)
        
        print(f"[{date_str}] 正在生成场景 3 (存储/带宽限制)...")
        if df_log is not None: process_scene3_log(df_log.copy()).to_csv(target_s3_dir / date_str / 'log/log.csv', index=False)
        if df_trace is not None: process_scene3_trace(df_trace.copy()).to_csv(target_s3_dir / date_str / 'trace/trace.csv', index=False)
        for metric_file in metric_files:
            df_metric = robust_read_csv(metric_file)
            if df_metric is not None: process_scene3_metric(df_metric.copy()).to_csv(target_s3_dir / date_str / 'metric' / metric_file.name, index=False)
            
    print("\n--- 所有任务处理完成！ ---")


if __name__ == "__main__":
    main()