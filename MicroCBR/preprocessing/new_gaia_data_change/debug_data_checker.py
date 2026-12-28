#!/usr/bin/env python3
"""
GAIA Data Structure Debugger & Checker

功能:
- 针对一个具体的 `anomaly_type` 的第一个事件进行深入诊断。
- 检查文件路径是否正确。
- 读取每个相关数据文件（metric, log, trace）的头部，并打印出实际的列名。
- 分析数据文件中的时间范围，并与 groundtruth 中的时间窗口进行对比。
- 输出一份清晰的诊断报告，帮助您快速定位数据不匹配的问题。

使用方法:
  python3 debug_data_checker.py --input /path/to/GAIA --type "memory_anomalies"
"""
import argparse
import logging
import pandas as pd
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(Path(__file__).stem)

def check_file(file_path: Path, event: pd.Series):
    print("-" * 60)
    print(f"正在检查文件: {file_path}")

    if not file_path.exists():
        print("  [❌ 结果] 文件未找到！")
        return

    print("  [✅ 结果] 文件已找到。")
    try:
        df_head = pd.read_csv(file_path, on_bad_lines='warn', nrows=5)
        print(f"  [ℹ️ 信息] 文件的前5行和列名:")
        print(df_head.to_string())
        
        # 猜测时间列和值列
        time_col_guess = None
        for col in ['timestamp', 'st_time', 'time']:
            if col in df_head.columns: time_col_guess = col; break
        if not time_col_guess: time_col_guess = df_head.columns[0]

        value_col_guess = None
        if 'value' in df_head.columns: value_col_guess = 'value'
        elif len(df_head.columns) > 1: value_col_guess = df_head.columns[1]

        print(f"  [🤔 推断] 脚本推断 '时间列' 为: '{time_col_guess}'")
        if 'metric' in str(file_path):
             print(f"  [🤔 推断] 脚本推断 '数值列' 为: '{value_col_guess}'")

        df_full = pd.read_csv(file_path, on_bad_lines='warn', usecols=[time_col_guess])
        df_full[time_col_guess] = pd.to_datetime(df_full[time_col_guess], errors='coerce').dropna()
        
        min_time, max_time = df_full[time_col_guess].min(), df_full[time_col_guess].max()
        print(f"  [ℹ️ 信息] 在此文件中找到的完整时间范围:")
        print(f"    - 从: {min_time}")
        print(f"    - 到: {max_time}")

        st_time, ed_time = event['st_time'], event['ed_time']
        print(f"  [ℹ️ 信息] Ground Truth 要求的时间窗口:")
        print(f"    - 从: {st_time}")
        print(f"    - 到: {ed_time}")
        
        # 检查重叠
        overlap = (min_time <= ed_time) and (max_time >= st_time)
        if overlap:
            print("  [✅ 结论] 时间窗口有重叠！数据应该能被正确过滤。")
        else:
            print("  [❌ 结论] 时间窗口没有重叠！这是导致得分为0的直接原因。")

    except Exception as e:
        print(f"  [❌ 错误] 处理文件时发生错误: {e}")

def main():
    parser = argparse.ArgumentParser(description="GAIA Data Structure Debugger & Checker")
    parser.add_argument("-i", "--input", type=Path, required=True, help="GAIA数据集的根目录路径。")
    parser.add_argument("-t", "--type", type=str, required=True, help="要进行诊断的 anomaly_type 字符串。")
    args = parser.parse_args()

    if not args.input.is_dir():
        logger.error(f"输入目录不存在: {args.input}"); return

    gt_files = list(args.input.rglob("groundtruth.csv"))
    if not gt_files:
        logger.error("未找到任何 groundtruth.csv 文件。"); return

    all_events_df = pd.concat([pd.read_csv(f).assign(date_dir=f.parent) for f in gt_files], ignore_index=True)
    target_type = args.type.strip('[]')
    
    events_for_type = all_events_df[all_events_df['anomaly_type'].str.strip('[]') == target_type]
    if events_for_type.empty:
        logger.error(f"未找到类型为 '{target_type}' 的事件。"); return

    # 只诊断第一个找到的事件
    first_event = events_for_type.iloc[0]
    first_event['st_time'] = pd.to_datetime(first_event['st_time'])
    first_event['ed_time'] = pd.to_datetime(first_event['ed_time'])
    date_dir = first_event['date_dir']

    logger.info("="*80)
    logger.info(f"开始对 anomaly_type='{target_type}' 的第一个事件进行诊断...")
    logger.info(f"事件所在目录: {date_dir}")
    logger.info(f"事件时间窗口: {first_event['st_time']} -> {first_event['ed_time']}")
    logger.info("="*80)

    # 检查日志文件
    check_file(date_dir / 'log' / 'log.csv', first_event)
    
    # 检查追踪文件
    check_file(date_dir / 'trace' / 'trace.csv', first_event)

    # 检查指标文件
    metric_dir = date_dir / 'metric'
    if metric_dir.is_dir():
        for metric_file in sorted(list(metric_dir.glob('*.csv')))[:5]: # 只检查前5个指标文件
            check_file(metric_file, first_event)
    else:
        print(f"\n[❌ 结果] 指标目录 {metric_dir} 未找到！")

if __name__ == "__main__":
    main()