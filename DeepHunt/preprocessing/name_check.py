import os
import pandas as pd
from joblib import Parallel, delayed
from tqdm.auto import tqdm
import sys

# ================= 配置区域 =================
# 请修改为您数据集的实际根目录
RAW_DATA_ROOT = os.environ.get("DEEPHUNT_RAW_DATA_ROOT", "data/raw")

# 定义各模态数据中表示“服务名”的列名
# 根据您之前的 csv_2_pkl.py 逻辑推断
COL_NAMES = {
    'metric': 'cmdb_id',      # Metric数据中的服务名列
    'trace': 'service_name',  # Trace数据中的服务名列 (作为黄金标准)
    'log': 'service',         # Log数据中的服务名列
    'gt': 'service'           # Ground Truth中的服务名列
}
# ===========================================

def get_unique_from_file(file_path, col_name, data_type):
    """
    从单个CSV文件中高效提取指定列的唯一值。
    """
    try:
        # 只读取需要的列，极大减少内存占用
        # engine='c' 通常更快
        df = pd.read_csv(file_path, usecols=[col_name], 
                         engine='c', on_bad_lines='skip',
                         dtype={col_name: str}) # 强制作为字符串读取
        
        # 提取非空值，去除首尾空格
        unique_names = set(df[col_name].dropna().str.strip())
        return unique_names
    except ValueError:
        # 某些文件可能不包含指定的列
        # print(f"Warning: Column '{col_name}' not found in {file_path}")
        return set()
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return set()

def collect_files(root_dir):
    """收集所有日期的文件路径"""
    files = {'metric': [], 'trace': [], 'log': [], 'gt': []}
    
    date_folders = sorted([d for d in os.listdir(root_dir) 
                           if os.path.isdir(os.path.join(root_dir, d))])
    
    print(f"正在扫描 {len(date_folders)} 个日期文件夹...")
    
    for date_folder in date_folders:
        date_path = os.path.join(root_dir, date_folder)
        
        # Metric
        metric_path = os.path.join(date_path, 'metric')
        if os.path.exists(metric_path):
            for f in os.listdir(metric_path):
                if f.endswith(".csv"):
                    files['metric'].append(os.path.join(metric_path, f))
        
        # Trace
        trace_path = os.path.join(date_path, 'trace', 'trace.csv')
        if os.path.exists(trace_path):
            files['trace'].append(trace_path)
            
        # Log
        log_path = os.path.join(date_path, 'log', 'log.csv')
        if os.path.exists(log_path):
            files['log'].append(log_path)
            
        # Ground Truth
        gt_path = os.path.join(date_path, 'groundtruth.csv')
        if os.path.exists(gt_path):
            files['gt'].append(gt_path)
            
    return files

def print_set_preview(s, label, limit=10):
    """打印集合的预览"""
    sorted_list = sorted(list(s))
    print(f"\n--- {label} (共 {len(s)} 个) ---")
    if len(s) == 0:
        print("(空)")
        return
    
    # 打印前几个
    print(f"示例 (前{limit}个): {sorted_list[:limit]}")
    
    # 检查是否有典型的大小写或分隔符问题
    example = sorted_list[0]
    print(f"格式样本: '{example}'")

def main():
    if not os.path.exists(RAW_DATA_ROOT):
        print(f"错误: 数据根目录不存在: {RAW_DATA_ROOT}")
        return

    file_paths = collect_files(RAW_DATA_ROOT)
    unique_services = {}

    print("\n开始并行提取唯一服务名...")
    
    # 并行处理每种模态
    for dtype, paths in file_paths.items():
        col_name = COL_NAMES[dtype]
        if not paths:
            print(f"警告: 没有找到 {dtype} 类型的文件。")
            unique_services[dtype] = set()
            continue
            
        print(f"正在处理 {dtype.upper()} (列名: {col_name}, 文件数: {len(paths)})...")
        
        # 并行读取
        sets = Parallel(n_jobs=-1)(
            delayed(get_unique_from_file)(fp, col_name, dtype) 
            for fp in tqdm(paths, desc=f"读取 {dtype}")
        )
        
        # 合并集合
        master_set = set().union(*sets)
        # 移除空字符串
        master_set = {s for s in master_set if s}
        unique_services[dtype] = master_set

    print("\n" + "="*30 + " 服务名审计报告 " + "="*30)
    
    # 1. 概览
    trace_set = unique_services['trace']
    print(f"【黄金标准】Trace中发现的服务数: {len(trace_set)}")
    print(f"Metric中发现的服务数: {len(unique_services['metric'])}")
    print(f"Log中发现的服务数: {len(unique_services['log'])}")
    print(f"Ground Truth中发现的服务数: {len(unique_services['gt'])}")
    
    if len(trace_set) == 0:
        print("\n错误: Trace数据中没有找到任何服务名。后续对比无法进行。请检查列名配置。")
        return

    # 打印Trace服务名示例，用于肉眼检查命名规范
    print_set_preview(trace_set, "Trace服务名示例 (系统节点)")

    # 2. 详细对比分析
    targets = ['metric', 'log', 'gt']
    labels = {'metric': 'Metric', 'log': 'Log', 'gt': 'Ground Truth (真值)'}
    
    for target in targets:
        target_set = unique_services[target]
        label = labels[target]
        
        print(f"\n>>> 对比分析: {label} vs Trace (黄金标准)")
        
        # 完全匹配的
        common = target_set.intersection(trace_set)
        print(f"  完全匹配的服务数: {len(common)} / {len(target_set)}")
        
        # 在目标中存在，但在Trace中不存在 (这些数据会被丢弃或导致评估失败)
        not_in_trace = target_set - trace_set
        if not_in_trace:
            print(f"  [严重] 存在于 {label} 但不在 Trace 中的服务 ({len(not_in_trace)}个):")
            print(f"    这部分数据在预处理中会被丢弃，或导致根因无法匹配。")
            print(f"    示例: {sorted(list(not_in_trace))[:20]} ...")
            
            # 尝试进行模糊匹配分析 (检查是否只是大小写或分隔符问题)
            trace_lower = {s.lower().replace('_', '-').replace('.', '') for s in trace_set}
            recoverable = []
            for name in not_in_trace:
                normalized = name.lower().replace('_', '-').replace('.', '')
                if normalized in trace_lower:
                    recoverable.append(name)
            
            if recoverable:
                print(f"    [分析] 其中 {len(recoverable)} 个可能通过简单的归一化(小写/替换分隔符)找回。")
                print(f"    例如: {recoverable[:5]}")
        else:
            print(f"  [完美] 所有 {label} 中的服务都在 Trace 中找到了对应的节点。")

if __name__ == "__main__":
    main()