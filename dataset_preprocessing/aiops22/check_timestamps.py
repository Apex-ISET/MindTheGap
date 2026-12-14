import os
import pandas as pd
import glob
from datetime import timedelta

def get_file_timestamp_range(file_path):
    """
    辅助函数：读取单个文件并返回其最早和最晚的时间戳。
    返回 (min_ts, max_ts, record_count, time_col_name)
    """
    try:
        df = pd.read_csv(file_path)
        if df.empty:
            return None, None, 0, None

        time_col = None
        is_unix_timestamp = False
        if 'st_time' in df.columns:
            time_col = 'st_time'
        elif 'timestamp' in df.columns:
            time_col = 'timestamp'
            is_unix_timestamp = True
        
        if not time_col:
            return None, None, 0, None

        if is_unix_timestamp:
            df[time_col] = pd.to_datetime(df[time_col], unit='s', errors='coerce')
        else:
            df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
        
        df.dropna(subset=[time_col], inplace=True)
        if df.empty:
            return None, None, 0, time_col

        return df[time_col].min(), df[time_col].max(), len(df), time_col
    except FileNotFoundError:
        return 'FileNotFound', None, 0, None
    except Exception as e:
        print(f"    -> [错误] 处理文件 {os.path.basename(file_path)} 时出错: {e}")
        return None, None, 0, None

def check_single_file(file_path):
    """
    检查单个文件 (如 groundtruth, log, trace) 并打印其时间范围。
    """
    print(f"\n--- 正在检查: {file_path}")
    min_ts, max_ts, record_count, time_col = get_file_timestamp_range(file_path)

    if min_ts == 'FileNotFound':
        print(f"    -> [错误] 文件未找到。")
        return
    if not time_col:
        print(f"    -> [警告] 无法找到时间列或文件为空。")
        return
    if record_count == 0:
        print(f"    -> 时间列: '{time_col}', 但无有效时间数据。")
        return

    if time_col == 'st_time': # st_time列被我们定义为UTC+8
        min_utc8, max_utc8 = min_ts, max_ts
        min_utc0, max_utc0 = min_utc8 - timedelta(hours=8), max_utc8 - timedelta(hours=8)
    else: # timestamp列被我们定义为UTC+0
        min_utc0, max_utc0 = min_ts, max_ts
        min_utc8, max_utc8 = min_utc0 + timedelta(hours=8), max_utc0 + timedelta(hours=8)

    print(f"    时间列: '{time_col}' (共 {record_count} 条有效记录)")
    print(f"    UTC+0 范围: [{min_utc0.strftime('%Y-%m-%d %H:%M:%S')}] -> [{max_utc0.strftime('%Y-%m-%d %H:%M:%S')}]")
    print(f"    UTC+8 范围: [{min_utc8.strftime('%Y-%m-%d %H:%M:%S')}] -> [{max_utc8.strftime('%Y-%m-%d %H:%M:%S')}]")


def check_metric_directory(metric_dir):
    """
    <<< 新增功能 >>>
    检查Metric目录下的所有CSV文件，并打印一个整合后的总体时间范围。
    """
    print(f"\n--- 正在检查: {metric_dir} (所有.csv文件)")
    metric_files = sorted(glob.glob(os.path.join(metric_dir, '*.csv')))
    
    if not metric_files:
        print("    -> [警告] Metric目录下没有找到任何CSV文件。")
        return

    overall_min = pd.Timestamp.max
    overall_max = pd.Timestamp.min
    total_records = 0
    
    for f in metric_files:
        min_ts, max_ts, record_count, _ = get_file_timestamp_range(f)
        if record_count > 0:
            if min_ts < overall_min: overall_min = min_ts
            if max_ts > overall_max: overall_max = max_ts
            total_records += record_count
            
    if total_records == 0:
        print(f"    -> 在 {len(metric_files)} 个文件中未找到有效的指标数据。")
        return

    # 指标文件的时间戳总是UTC+0
    min_utc0, max_utc0 = overall_min, overall_max
    min_utc8, max_utc8 = min_utc0 + timedelta(hours=8), max_utc0 + timedelta(hours=8)

    print(f"    时间列: 'timestamp' (共 {len(metric_files)} 个文件, {total_records} 条总记录)")
    print(f"    UTC+0 范围: [{min_utc0.strftime('%Y-%m-%d %H:%M:%S')}] -> [{max_utc0.strftime('%Y-%m-%d %H:%M:%S')}]")
    print(f"    UTC+8 范围: [{min_utc8.strftime('%Y-%m-%d %H:%M:%S')}] -> [{max_utc8.strftime('%Y-%m-%d %H:%M:%S')}]")


def main():
    """
    主函数，遍历aiops目录下的所有日期文件夹并启动检查。
    """
    base_dir = os.getcwd()
    print(f"开始检查目录: {base_dir}")

    date_dirs = sorted([d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d)) and d.startswith('2022-')])

    if not date_dirs:
        print("\n[错误] 在当前目录下未找到任何日期文件夹 (例如 '2022-05-01')。")
        return

    for date_dir in date_dirs:
        print(f"\n==================== 日期: {date_dir} ====================")
        
        # 依旧单独检查 groundtruth, log, trace
        check_single_file(os.path.join(date_dir, 'groundtruth.csv'))
        check_single_file(os.path.join(date_dir, 'log', 'log.csv'))
        check_single_file(os.path.join(date_dir, 'trace', 'trace.csv'))
        
        # <<< 关键修改：对 metric 目录进行整合检查 >>>
        check_metric_directory(os.path.join(date_dir, 'metric'))


if __name__ == "__main__":
    main()
    print("\n检查完成。")