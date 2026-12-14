import os
import pandas as pd
import glob
from datetime import datetime, timedelta # <<< 1. 导入 timedelta

def process_groundtruth():
    """处理groundtruth数据 (已增加UTC+8时区调整)"""
    # 获取当前脚本目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 定义输出目录
    output_base_dir = os.path.join(os.path.dirname(current_dir), "NewDataset", "aiops")
    
    # 定义groundtruth文件夹路径
    groundtruth_dir = os.path.join(current_dir, "groundtruth")
    
    print(f"处理groundtruth数据并输出到: {output_base_dir}")
    
    groundtruth_files = glob.glob(os.path.join(groundtruth_dir, "groundtruth-*.json"))
    
    if not groundtruth_files:
        print(f"警告: 在目录 {groundtruth_dir} 中找不到任何 groundtruth-*.json 文件。")

    for gt_file in groundtruth_files:
        try:
            filename = os.path.basename(gt_file)
            date = filename.replace("groundtruth-", "").replace(".json", "")
            
            print(f"正在处理 {date} 的groundtruth数据...")
            
            os.makedirs(os.path.join(output_base_dir, date), exist_ok=True)
            output_file = os.path.join(output_base_dir, date, "groundtruth.csv")
            
            df = pd.read_json(gt_file)
            df = df[df['level'] != 'node']
            
            result_rows = []
            for _, row in df.iterrows():
                new_row = {'date': date}
                
                if row['level'] == 'service':
                    new_row['service'] = row['cmdb_id']
                    new_row['instance'] = row['cmdb_id']
                elif row['level'] == 'pod':
                    service_name = '-'.join(row['cmdb_id'].split('-')[:-1])
                    if not service_name: 
                        service_name = row['cmdb_id'].split('2-')[0]
                    new_row['service'] = service_name
                    new_row['instance'] = row['cmdb_id']
                else:
                    continue

                new_row['level'] = row['level']
                new_row['anomaly_type'] = row['failure_type']
                
                ts_value = row['timestamp']
                
                if isinstance(ts_value, pd.Timestamp):
                    unix_ts = ts_value.timestamp()
                    dt_utc = datetime.utcfromtimestamp(unix_ts)
                else:
                    dt_utc = datetime.utcfromtimestamp(int(ts_value))
                
                # *** 关键修改: 将UTC时间增加8小时，转换为UTC+8时间 ***
                dt_utc8 = dt_utc + timedelta(hours=8)
                
                new_row['st_time'] = dt_utc8.strftime("%Y-%m-%d %H:%M:%S.000000")
                
                result_rows.append(new_row)
            
            if result_rows:
                result_df = pd.DataFrame(result_rows)
                result_df = result_df.sort_values(by='st_time', ascending=True)
                result_df = result_df[['date', 'service', 'instance', 'level', 'anomaly_type', 'st_time']]
                result_df.to_csv(output_file, index=False)
                print(f"已保存groundtruth数据到 {output_file}")
            else:
                print(f"警告: 在文件 {gt_file} 中未找到 level 为 'service' 或 'pod' 的有效数据。")

        except Exception as e:
            print(f"处理 {gt_file} 时出错: {str(e)}")

if __name__ == "__main__":
    process_groundtruth()
    print("Groundtruth数据处理完成")