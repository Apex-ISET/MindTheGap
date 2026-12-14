import os
import pandas as pd
import re
from pathlib import Path

def process_trace():
    """处理trace数据，修复cmdb_id错误并转换为目标格式 (已使用正确的parent_span列名)"""
    # 定义需要处理的五天日期
    dates = ['2022-05-01', '2022-05-03', '2022-05-05', '2022-05-07', '2022-05-09']
    
    # 获取当前脚本目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 定义输出目录 (目标 NewDataset 目录与 AIOpsData22 目录同级)
    output_base_dir = os.path.join(os.path.dirname(current_dir), "NewDataset", "aiops")
    
    print(f"处理trace数据并输出到: {output_base_dir}")
    
    # 处理每一天的trace数据
    for date in dates:
        print(f"正在处理 {date} 的trace数据...")
        
        trace_output_dir = os.path.join(output_base_dir, date, 'trace')
        os.makedirs(trace_output_dir, exist_ok=True)
        
        input_file = os.path.join(current_dir, date, "cloudbed", "trace", "all", "trace_jaeger-span.csv")
        output_file = os.path.join(trace_output_dir, "trace.csv")
        
        if os.path.isfile(input_file):
            try:
                df = pd.read_csv(input_file)
                
                # *** 关键修改: 使用用户发现的正确列名 'parent_span' ***
                df.rename(columns={'parent_span': 'parent_id'}, inplace=True)
                
                # 检查 parent_id 列是否存在，以防万一
                if 'parent_id' not in df.columns:
                    print(f"警告: 关键列 'parent_span' 不存在。将创建空列。")
                    df['parent_id'] = ''

                # 1. 修复cmdb_id列中的错误
                def fix_service_name(cmdb_id):
                    if not isinstance(cmdb_id, str):
                        return cmdb_id
                    if re.match(r'(\w+)2-(\d+)', cmdb_id):
                        return re.sub(r'(\w+)2-(\d+)', r'\1', cmdb_id)
                    return cmdb_id
                
                df['service_name'] = df['cmdb_id'].apply(fix_service_name)
                
                # 2. 统一处理时间戳和持续时间
                def convert_to_seconds_format(value):
                    try:
                        value_int = int(float(value))
                        value_str = str(value_int).zfill(13)[:11]
                        return float(value_str[:10] + '.' + value_str[10:])
                    except (ValueError, TypeError):
                        return 0.0

                df['ed_time'] = df['timestamp'].apply(convert_to_seconds_format)
                df['timestamp'] = df['ed_time']
                df['duration_converted'] = df['duration'].apply(convert_to_seconds_format)
                
                # 3. 计算st_time
                df['st_time'] = df['ed_time'] - df['duration_converted']
                
                # 4. 添加date列
                df['date'] = date
                
                # 5. 选择并重新排序列
                # 确保所有需要的列都存在
                required_cols = [
                    'timestamp', 'service_name', 'trace_id', 'span_id', 'parent_id',
                    'st_time', 'ed_time', 'status_code', 'operation_name', 'date'
                ]
                for col in required_cols:
                    if col not in df.columns:
                        df[col] = '' # 如果有其他列缺失，也创建空列
                        print(f"警告: 列 '{col}' 缺失，已创建为空列。")

                result_df = df[required_cols]
                
                result_df = result_df.rename(columns={'operation_name': 'message'})
                
                result_df.to_csv(output_file, index=False)
                print(f"成功处理 {date} 的trace数据，已转换为目标格式")
            except Exception as e:
                print(f"处理 {date} 时出错: {str(e)}")
        else:
            print(f"警告: 找不到输入文件 {input_file}")

if __name__ == "__main__":
    process_trace()
    print("Trace数据处理完成")