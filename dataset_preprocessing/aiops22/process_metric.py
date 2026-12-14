import os
import pandas as pd
import glob
from pathlib import Path

def process_container_metrics():
    """处理容器指标数据"""
    dates = ['2022-05-01', '2022-05-03', '2022-05-05', '2022-05-07', '2022-05-09']
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 定义输出目录 (*** 路径修正 ***)
    output_base_dir = os.path.join(os.path.dirname(current_dir), "NewDataset", "aiops")
    
    print(f"处理容器指标并输出到: {output_base_dir}")
    
    for date in dates:
        print(f"正在处理 {date} 的容器指标数据...")
        metric_output_dir = os.path.join(output_base_dir, date, 'metric')
        os.makedirs(metric_output_dir, exist_ok=True)
        input_dir = os.path.join(current_dir, date, "cloudbed", "metric", "container")
        
        if os.path.isdir(input_dir):
            csv_files = glob.glob(os.path.join(input_dir, "*.csv"))
            all_metrics = {}
            for csv_file in csv_files:
                try:
                    metric_name = os.path.basename(csv_file).replace("kpi_", "").replace(".csv", "")
                    df = pd.read_csv(csv_file)
                    df['timestamp'] = df['timestamp'].astype(str) + '.0'
                    df['cmdb_id'] = df['cmdb_id'].str.split('.', n=1).str[1]
                    df['date'] = date
                    
                    if metric_name in all_metrics:
                        all_metrics[metric_name] = pd.concat([all_metrics[metric_name], df])
                    else:
                        all_metrics[metric_name] = df
                except Exception as e:
                    print(f"处理 {csv_file} 时出错: {str(e)}")
            
            for metric_name, df in all_metrics.items():
                output_file = os.path.join(metric_output_dir, f"{metric_name}.csv")
                df.to_csv(output_file, index=False)
                print(f"已保存 {metric_name} 指标数据到 {output_file}")
        else:
            print(f"警告: 找不到输入目录 {input_dir}")

def process_service_metrics():
    """处理服务指标数据"""
    dates = ['2022-05-01', '2022-05-03', '2022-05-05', '2022-05-07', '2022-05-09']
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # 定义输出目录 (*** 路径修正 ***)
    output_base_dir = os.path.join(os.path.dirname(current_dir), "NewDataset", "aiops")

    print(f"处理服务指标并输出到: {output_base_dir}")
    
    metric_descriptions = {
        'rr': 'request_rate', 'sr': 'success_rate',
        'mrt': 'mean_response_time', 'count': 'request_count'
    }
    
    for date in dates:
        print(f"正在处理 {date} 的服务指标数据...")
        metric_output_dir = os.path.join(output_base_dir, date, 'metric')
        os.makedirs(metric_output_dir, exist_ok=True)
        input_file = os.path.join(current_dir, date, "cloudbed", "metric", "service", "metric_service.csv")
        
        if os.path.isfile(input_file):
            try:
                df = pd.read_csv(input_file)
                df['cmdb_id'] = df['service'].str.replace('-grpc', '').str.replace('-http', '')
                df['timestamp'] = df['timestamp'].astype(str) + '.0'
                df['date'] = date
                
                for metric_short, metric_full in metric_descriptions.items():
                    metric_df = df[['timestamp', 'cmdb_id', metric_short, 'date']].copy()
                    metric_df.rename(columns={metric_short: 'value'}, inplace=True)
                    metric_df['kpi_name'] = metric_full
                    metric_df = metric_df[['timestamp', 'cmdb_id', 'kpi_name', 'value', 'date']]
                    output_file = os.path.join(metric_output_dir, f"service_{metric_full}.csv")
                    metric_df.to_csv(output_file, index=False)
                    print(f"已保存 service_{metric_full} 指标数据到 {output_file}")
            except Exception as e:
                print(f"处理 {input_file} 时出错: {str(e)}")
        else:
            print(f"警告: 找不到输入文件 {input_file}")

if __name__ == "__main__":
    process_container_metrics()
    process_service_metrics()
    print("指标数据处理完成")