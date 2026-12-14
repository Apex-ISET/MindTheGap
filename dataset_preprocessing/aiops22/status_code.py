import csv
from collections import Counter
import os

def count_status_codes(input_dir):
    """统计 input_dir 下所有日期目录/trace/trace.csv 中的 status_code 出现次数"""
    status_code_counter = Counter()

    # 遍历 input_dir 下的所有子目录（假设这些是日期目录）
    for date_dir in os.listdir(input_dir):
        date_dir_path = os.path.join(input_dir, date_dir)
        if not os.path.isdir(date_dir_path):
            continue  # 跳过非目录文件

        # 检查是否存在 trace/trace.csv
        trace_csv_path = os.path.join(date_dir_path, "trace", "trace.csv")
        if not os.path.exists(trace_csv_path):
            print(f"警告: {trace_csv_path} 不存在，跳过")
            continue

        # 读取并统计 status_code
        try:
            with open(trace_csv_path, mode='r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    if 'status_code' in row:
                        status_code_counter[row['status_code']] += 1
                    else:
                        print(f"错误: {trace_csv_path} 中没有 'status_code' 字段")
                        break
        except Exception as e:
            print(f"处理 {trace_csv_path} 时出错: {e}")

    # 输出统计结果
    print("\n状态码统计结果:")
    for status_code, count in status_code_counter.most_common():  # 按出现次数排序
        print(f"状态码 {status_code}: 出现 {count} 次")

if __name__ == "__main__":
    import sys
    input_dir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("AIOPS_DATA_DIR", "datasets/NewDataset/aiops")
    if not os.path.isdir(input_dir):
        print(f"错误: 目录 {input_dir} 不存在")
    else:
        count_status_codes(input_dir)