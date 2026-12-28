# --- START OF FILE: aiops_data_inspector.py ---
#!/usr/bin/env python3

"""
AIOpsData22 Dataset Inspector (侦察脚本)

功能:
- 自动扫描并分析 AIOpsData22 数据集的目录结构、文件命名和内容格式。
- 生成一份清晰的诊断报告，高亮出与 GAIA 数据集相比的关键差异。
- 为修改 `auto_mapper_final_fixed.py` 提供精确、可操作的情报。

使用方法:
  python3 aiops_data_inspector.py --input /path/to/AIOpsData22
"""
import argparse
import json
import pandas as pd
from pathlib import Path
import random

def inspect_dataset(root_path: Path):
    """主函数，执行数据集的全面侦察。"""
    print("="*80)
    print(f"🕵️  开始侦察 AIOpsData22 数据集，根目录: {root_path}")
    print("="*80)

    if not root_path.is_dir():
        print(f"❌ 错误: 目录不存在 -> {root_path}")
        return

    # --- 1. 目录结构和文件命名分析 ---
    print("\n[INFO] 1. 目录结构与文件命名分析...")
    
    # 随机选择一个日期目录进行深度分析
    date_dirs = [d for d in root_path.iterdir() if d.is_dir() and d.name.startswith('2022-')]
    if not date_dirs:
        print("❌ 错误: 在根目录下未找到任何日期文件夹 (如 '2022-05-01')。")
        return
    
    sample_date_dir = random.choice(date_dirs)
    print(f"随机选择样本日期目录进行分析: {sample_date_dir.name}")

    metric_files = list(sample_date_dir.rglob("metric/**/*.csv"))
    log_files = list(sample_date_dir.rglob("log/**/*.csv"))
    trace_files = list(sample_date_dir.rglob("trace/**/*.csv"))
    
    print("\n--- 样本文件路径 ---")
    print(f"  指标文件 (Metric) 示例: {metric_files[0] if metric_files else '未找到'}")
    print(f"  日志文件 (Log) 示例:    {log_files[0] if log_files else '未找到'}")
    print(f"  追踪文件 (Trace) 示例:   {trace_files[0] if trace_files else '未找到'}")
    print("👉 [注意] 路径结构已变为 '.../{date}/cloudbed/{type}/...'，不再是 '.../{date}/{type}/'。")


    # --- 2. Ground Truth 分析 ---
    print("\n[INFO] 2. Ground Truth 文件分析...")
    gt_dir = root_path / 'groundtruth'
    if not gt_dir.is_dir():
        print("❌ 错误: 未找到 'groundtruth' 目录。")
    else:
        gt_files = list(gt_dir.glob("*.json"))
        if not gt_files:
            print("❌ 错误: 在 'groundtruth' 目录中未找到任何 .json 文件。")
        else:
            sample_gt_file = gt_files[0]
            print(f"  找到 Ground Truth 文件，格式为 JSON: {sample_gt_file.name}")
            try:
                with open(sample_gt_file, 'r') as f:
                    gt_data = json.load(f)
                
                print("\n--- Ground Truth JSON 结构 (第一个条目示例) ---")
                if isinstance(gt_data, list) and gt_data:
                    sample_record = gt_data[0]
                    print(json.dumps(sample_record, indent=2))
                    print("\n👉 [注意] Ground Truth 关键字段:")
                    print(f"  - 开始时间: '{'startTime' if 'startTime' in sample_record else '未知'}' (需要映射到 st_time)")
                    print(f"  - 结束时间: '{'endTime' if 'endTime' in sample_record else '未知'}' (需要映射到 ed_time)")
                    print(f"  - 异常类型: '{'fault_type' if 'fault_type' in sample_record else '未知'}' (需要映射到 anomaly_type)")
                else:
                    print("JSON 文件不是一个非空列表。")

            except Exception as e:
                print(f"❌ 读取或解析JSON文件失败: {e}")

    # --- 3. 数据文件内容 (Schema) 分析 ---
    print("\n[INFO] 3. 数据文件内容 (Schema) 分析...")

    file_types_to_inspect = {
        "指标 (Metric)": metric_files,
        "日志 (Log)": log_files,
        "追踪 (Trace)": trace_files
    }

    for file_type, files in file_types_to_inspect.items():
        print(f"\n--- 分析: {file_type} 文件 ---")
        if not files:
            print("  未找到该类型的文件。")
            continue
        
        sample_file = random.choice(files)
        print(f"  随机抽样文件: {sample_file.name}")
        try:
            df = pd.read_csv(sample_file, nrows=5)
            print("  文件前5行内容:")
            print(df.to_string())
            print("\n  列名 (Columns):")
            print(list(df.columns))
            print("\n  列数据类型 (Dtypes):")
            print(df.dtypes)
            
            # 尝试推断时间戳列
            time_col_candidate = None
            for col in ['timestamp', 'time', 'date', 'startTime']:
                if col in df.columns:
                    time_col_candidate = col
                    break
            
            print(f"\n👉 [注意] {file_type} 关键列推断:")
            if time_col_candidate:
                col_dtype = df[time_col_candidate].dtype
                sample_val = df[time_col_candidate].iloc[0]
                unit = '未知'
                if pd.api.types.is_numeric_dtype(col_dtype):
                    if len(str(int(sample_val))) == 10: unit = "秒 (s)"
                    elif len(str(int(sample_val))) == 13: unit = "毫秒 (ms)"
                print(f"  - 时间戳列很可能是 '{time_col_candidate}' (类型: {col_dtype}, 单位推断: {unit})")
            else:
                print("  - 未能自动推断出时间戳列。请手动检查。")

            if file_type == "指标 (Metric)":
                value_col = 'value' if 'value' in df.columns else '未知'
                print(f"  - 指标值列很可能是 '{value_col}'")
            elif file_type == "日志 (Log)":
                msg_col = 'message' if 'message' in df.columns else ('log' if 'log' in df.columns else '未知')
                print(f"  - 日志消息列很可能是 '{msg_col}'")
            
        except Exception as e:
            print(f"❌ 读取或分析文件失败: {e}")

    print("\n" + "="*80)
    print("🕵️  侦察结束。请根据以上报告修改您的主分析脚本。")
    print("="*80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AIOpsData22 Dataset Inspector (侦察脚本)")
    parser.add_argument("-i", "--input", type=Path, required=True, help="AIOpsData22 数据集的根目录路径。")
    args = parser.parse_args()
    inspect_dataset(args.input)

# --- END OF FILE: aiops_data_inspector.py ---