import os
import pandas as pd
from pathlib import Path

def process_logs():
    dates = ['2022-05-01', '2022-05-03', '2022-05-05', '2022-05-07', '2022-05-09']
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 定义输出目录 (*** 路径修正 ***)
    output_base_dir = os.path.join(os.path.dirname(current_dir), "NewDataset", "aiops")
    
    print(f"将处理日志并输出到: {output_base_dir}")
    os.makedirs(output_base_dir, exist_ok=True)
    
    for date in dates:
        print(f"正在处理 {date} 的日志数据...")
        
        # 创建输出目录结构
        os.makedirs(os.path.join(output_base_dir, date, 'log'), exist_ok=True)
        os.makedirs(os.path.join(output_base_dir, date, 'trace'), exist_ok=True)
        os.makedirs(os.path.join(output_base_dir, date, 'metric'), exist_ok=True)
        
        input_file = os.path.join(current_dir, date, "cloudbed", "log", "all", "log_filebeat-testbed-log-service.csv")
        output_file = os.path.join(output_base_dir, date, 'log', 'log.csv')
        
        if os.path.isfile(input_file):
            try:
                df = pd.read_csv(input_file)
                df['timestamp'] = df['timestamp'].astype(str) + '.0'
                df = df.rename(columns={'cmdb_id': 'service', 'value': 'message'})
                df['date'] = date
                df.to_csv(output_file, index=False)
                print(f"成功处理 {date} 的日志数据")
            except Exception as e:
                print(f"处理 {date} 时出错: {str(e)}")
        else:
            print(f"警告: 找不到输入文件 {input_file}")

if __name__ == "__main__":
    process_logs()
    print("日志数据处理完成")