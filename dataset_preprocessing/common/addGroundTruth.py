#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import datetime
from pathlib import Path
import pandas as pd

# 默认的持续时间（秒）
DEFAULT_DURATION = 600

# 数据集文件夹名称列表
DATASET_FOLDERS = ['tt']

def add_duration_and_ed_time(csv_path):
    """
    为给定的CSV文件添加duration和ed_time列
    
    参数:
        csv_path: groundtruth.csv文件的路径
    """
    try:
        # 读取CSV文件
        df = pd.read_csv(csv_path)
        
        # 检查是否已经有duration和ed_time列
        if 'duration' in df.columns and 'ed_time' in df.columns:
            print(f"文件 {csv_path} 已包含duration和ed_time列，跳过处理。")
            return
        
        # 添加duration列，值固定为600
        df['duration'] = DEFAULT_DURATION
        
        # 将st_time列转换为datetime类型
        df['st_time'] = pd.to_datetime(df['st_time'])
        
        # 计算ed_time (st_time + duration秒)
        df['ed_time'] = df['st_time'] + pd.Timedelta(seconds=DEFAULT_DURATION)
        
        # 将datetime格式化为与st_time相同的格式
        # 假设st_time的格式是'%Y-%m-%d %H:%M:%S.%f'
        df['st_time'] = df['st_time'].dt.strftime('%Y-%m-%d %H:%M:%S.%f')
        df['ed_time'] = df['ed_time'].dt.strftime('%Y-%m-%d %H:%M:%S.%f')
        
        # 保存修改后的CSV文件
        df.to_csv(csv_path, index=False)
        print(f"成功处理文件: {csv_path}")
    except Exception as e:
        print(f"处理文件 {csv_path} 时出错: {str(e)}")

def find_and_process_csv_files():
    """
    查找并处理所有数据集文件夹中的groundtruth.csv文件
    """
    # 获取脚本所在的目录
    script_dir = Path(__file__).parent.absolute()
    
    # 处理计数器
    processed_count = 0
    error_count = 0
    
    # 遍历数据集文件夹
    for dataset in DATASET_FOLDERS:
        dataset_path = script_dir / dataset
        
        if not dataset_path.exists():
            print(f"警告: 数据集文件夹 {dataset} 不存在，跳过。")
            continue
        
        # 寻找日期文件夹
        for date_folder in dataset_path.iterdir():
            if date_folder.is_dir():
                # 查找groundtruth.csv文件
                csv_file = date_folder / "groundtruth.csv"
                
                if csv_file.exists():
                    try:
                        add_duration_and_ed_time(csv_file)
                        processed_count += 1
                    except Exception as e:
                        print(f"处理文件 {csv_file} 时出错: {str(e)}")
                        error_count += 1
                else:
                    print(f"警告: 在 {date_folder} 中未找到groundtruth.csv文件。")
    
    print(f"\n处理完成! 成功处理了 {processed_count} 个文件，失败 {error_count} 个文件。")

if __name__ == "__main__":
    print("开始处理CSV文件...")
    find_and_process_csv_files()
    print("所有文件处理完成!")