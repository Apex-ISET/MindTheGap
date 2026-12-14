#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
数据集重组脚本：按服务名重新组织数据集
"""

import os
import shutil
import pandas as pd
import time
import re
from tqdm import tqdm
import logging
import gc
from typing import Set, List, Tuple, Optional, Dict, Any

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def get_script_paths() -> Dict[str, str]:
    """获取脚本相关路径信息"""
    # 获取脚本所在目录的绝对路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 定义源目录和目标目录
    source_dir = script_dir  # 脚本所在的目录就是源目录
    target_dir = os.path.join(os.path.dirname(script_dir), "NewDataset_ByService")  # 上一级目录
    
    # 定义GAIA数据集源目录
    gaia_source_dir = os.path.join(os.path.dirname(script_dir), "new_GAIA")
    
    paths = {
        "script_dir": script_dir,
        "source_dir": source_dir,
        "target_dir": target_dir,
        "gaia_source_dir": gaia_source_dir
    }
    
    return paths

def print_paths(paths: Dict[str, str]) -> None:
    """打印路径信息"""
    print(f"脚本目录: {paths['script_dir']}")
    print(f"GAIA源目录: {paths['gaia_source_dir']}")
    print(f"目标目录: {paths['target_dir']}")

def ensure_directories(paths: Dict[str, str]) -> None:
    """确保目标目录存在"""
    os.makedirs(paths["target_dir"], exist_ok=True)
    
    # 确保gaia目标目录存在
    gaia_target_dir = os.path.join(paths["target_dir"], "gaia")
    os.makedirs(gaia_target_dir, exist_ok=True)

def get_all_dates(dataset_path: str) -> List[str]:
    """获取数据集中的所有日期文件夹"""
    if not os.path.exists(dataset_path):
        logger.error(f"路径不存在: {dataset_path}")
        return []
    
    dates = [d for d in os.listdir(dataset_path) 
             if os.path.isdir(os.path.join(dataset_path, d)) and d[0].isdigit()]
    
    return sorted(dates)

def normalize_service_name(service_name: str) -> str:
    """
    标准化服务名，去除IP前缀部分
    例如：将"0.0.0.4.dbservice1"转换为"dbservice1"
    """
    # 使用正则表达式匹配形如"x.x.x.x."的IP前缀
    ip_prefix_pattern = r'^\d+\.\d+\.\d+\.\d+\.'
    if re.match(ip_prefix_pattern, service_name):
        return re.sub(ip_prefix_pattern, '', service_name)
    return service_name

def get_services_from_csv_chunked(csv_file: str, service_column: str, chunk_size: int = 100000) -> Set[str]:
    """从CSV文件中分批提取所有唯一的服务名，降低内存使用"""
    services = set()
    
    try:
        if not os.path.exists(csv_file):
            return services
            
        # 检查文件大小
        file_size = os.path.getsize(csv_file) / (1024 * 1024)  # 获取文件大小(MB)
        
        # 判断是否是metric文件，用于决定是否需要标准化服务名
        is_metric_file = 'metric' in csv_file and service_column == 'cmdb_id'
        
        if file_size > 10:  # 大于10MB的文件使用分块读取
            for chunk in pd.read_csv(csv_file, chunksize=chunk_size):
                if service_column in chunk.columns:
                    if is_metric_file:
                        # 对metric文件的cmdb_id列进行标准化
                        services.update([normalize_service_name(s) for s in chunk[service_column].dropna().unique()])
                    else:
                        services.update(chunk[service_column].dropna().unique())
        else:
            # 小文件直接读取
            df = pd.read_csv(csv_file)
            if service_column in df.columns:
                if is_metric_file:
                    # 对metric文件的cmdb_id列进行标准化
                    services.update([normalize_service_name(s) for s in df[service_column].dropna().unique()])
                else:
                    services.update(df[service_column].dropna().unique())
                
        # 主动释放内存
        gc.collect()
        
        return services
    except Exception as e:
        logger.error(f"读取文件 {csv_file} 时出错: {e}")
        return services

def collect_all_services(dataset_path: str, dates: List[str]) -> Set[str]:
    """收集数据集中所有的服务名"""
    all_services = set()
    
    for date in tqdm(dates, desc="收集服务列表"):
        date_path = os.path.join(dataset_path, date)
        
        # 从log.csv获取服务名
        log_file = os.path.join(date_path, "log", "log.csv")
        services_from_log = get_services_from_csv_chunked(log_file, "service")
        all_services.update(services_from_log)
        
        # 从trace.csv获取服务名
        trace_file = os.path.join(date_path, "trace", "trace.csv")
        services_from_trace = get_services_from_csv_chunked(trace_file, "service_name")
        all_services.update(services_from_trace)
        
        # 从metric文件夹中的指标文件获取服务名
        metric_dir = os.path.join(date_path, "metric")
        if os.path.exists(metric_dir):
            metric_files = [f for f in os.listdir(metric_dir) if f.endswith(".csv")]
            for metric_file in tqdm(metric_files, desc=f"处理{date}的指标文件", leave=False):
                metric_csv = os.path.join(metric_dir, metric_file)
                services_from_metric = get_services_from_csv_chunked(metric_csv, "cmdb_id")
                all_services.update(services_from_metric)
        
        # 主动释放内存
        gc.collect()
    
    # 移除空服务名
    if "" in all_services:
        all_services.remove("")
    
    return all_services

def process_csv_by_service_chunked(
    src_file: str, 
    dst_file: str, 
    service_column: str, 
    service_name: str,
    chunk_size: int = 100000
) -> None:
    """分块处理CSV文件，只保留指定服务的记录，降低内存使用"""
    if not os.path.exists(src_file):
        return
        
    try:
        # 确保目标目录存在
        os.makedirs(os.path.dirname(dst_file), exist_ok=True)
        
        # 检查文件大小决定处理方式
        file_size = os.path.getsize(src_file) / (1024 * 1024)  # 文件大小(MB)
        
        # 判断是否是metric文件，用于决定是否需要标准化服务名进行匹配
        is_metric_file = 'metric' in src_file and service_column == 'cmdb_id'
        
        if file_size > 10:  # 大文件分块处理
            # 第一个块，需要写入表头
            first_chunk = True
            for chunk in pd.read_csv(src_file, chunksize=chunk_size):
                if service_column in chunk.columns:
                    if is_metric_file:
                        # 对于metric文件，需要先标准化cmdb_id列，再进行匹配
                        chunk['normalized_service'] = chunk[service_column].apply(normalize_service_name)
                        filtered_chunk = chunk[chunk['normalized_service'] == service_name]
                        # 删除临时列
                        if 'normalized_service' in filtered_chunk.columns:
                            filtered_chunk = filtered_chunk.drop(columns=['normalized_service'])
                    else:
                        filtered_chunk = chunk[chunk[service_column] == service_name]
                    
                    if not filtered_chunk.empty:
                        if first_chunk:
                            filtered_chunk.to_csv(dst_file, index=False, mode='w')
                            first_chunk = False
                        else:
                            filtered_chunk.to_csv(dst_file, index=False, mode='a', header=False)
        else:
            # 小文件直接处理
            df = pd.read_csv(src_file)
            if service_column in df.columns:
                if is_metric_file:
                    # 对于metric文件，需要先标准化cmdb_id列，再进行匹配
                    df['normalized_service'] = df[service_column].apply(normalize_service_name)
                    filtered_df = df[df['normalized_service'] == service_name]
                    # 删除临时列
                    if 'normalized_service' in filtered_df.columns:
                        filtered_df = filtered_df.drop(columns=['normalized_service'])
                else:
                    filtered_df = df[df[service_column] == service_name]
                
                if not filtered_df.empty:
                    filtered_df.to_csv(dst_file, index=False)
        
        # 主动释放内存
        gc.collect()
                    
    except Exception as e:
        logger.error(f"处理文件 {src_file} 时出错: {e}")

def copy_groundtruth(src_file: str, dst_file: str) -> None:
    """复制groundtruth.csv文件"""
    try:
        if os.path.exists(src_file):
            os.makedirs(os.path.dirname(dst_file), exist_ok=True)
            shutil.copy2(src_file, dst_file)
    except Exception as e:
        logger.error(f"复制groundtruth文件 {src_file} 时出错: {e}")

def process_single_service_date(
    source_date_path: str,
    target_date_path: str,
    service: str
) -> None:
    """处理单个日期的单个服务"""
    # 处理日志数据
    source_log = os.path.join(source_date_path, "log", "log.csv")
    target_log = os.path.join(target_date_path, "log", "log.csv")
    process_csv_by_service_chunked(source_log, target_log, "service", service)
    
    # 处理追踪数据
    source_trace = os.path.join(source_date_path, "trace", "trace.csv")
    target_trace = os.path.join(target_date_path, "trace", "trace.csv")
    process_csv_by_service_chunked(source_trace, target_trace, "service_name", service)
    
    # 处理所有指标文件
    source_metric_dir = os.path.join(source_date_path, "metric")
    target_metric_dir = os.path.join(target_date_path, "metric")
    
    if os.path.exists(source_metric_dir):
        metric_files = [f for f in os.listdir(source_metric_dir) if f.endswith(".csv")]
        for metric_file in metric_files:
            source_metric = os.path.join(source_metric_dir, metric_file)
            target_metric = os.path.join(target_metric_dir, metric_file)
            process_csv_by_service_chunked(source_metric, target_metric, "cmdb_id", service)
    
    # 复制groundtruth.csv
    source_groundtruth = os.path.join(source_date_path, "groundtruth.csv")
    target_groundtruth = os.path.join(target_date_path, "groundtruth.csv")
    copy_groundtruth(source_groundtruth, target_groundtruth)

def process_dataset(source_path: str, target_path: str, dataset_name: str) -> None:
    """
    统一处理数据集的函数
    
    参数:
        source_path: 数据集源目录
        target_path: 处理后数据保存的目标目录
        dataset_name: 数据集名称
    """
    print(f"\n开始处理{dataset_name.upper()}数据集...")
    
    # 确保目标目录存在
    dataset_target_dir = os.path.join(target_path, dataset_name)
    os.makedirs(dataset_target_dir, exist_ok=True)
    
    # 获取所有日期文件夹
    dates = get_all_dates(source_path)
    if not dates:
        logger.warning(f"{dataset_name.upper()}数据集中未找到日期文件夹")
        return
    
    logger.info(f"在{dataset_name.upper()}数据集中找到 {len(dates)} 个日期文件夹")
    
    # 收集所有服务名
    print(f"收集{dataset_name.upper()}数据集中的所有服务名...")
    services = collect_all_services(source_path, dates)
    print(f"找到 {len(services)} 个服务")
    
    if not services:
        logger.warning(f"{dataset_name.upper()}数据集中未找到任何服务名")
        return
    
    # 处理每个日期的每个服务
    total_tasks = len(dates) * len(services)
    task_counter = 0
    
    for date_idx, date in enumerate(dates):
        progress_msg = f"处理日期 ({date_idx+1}/{len(dates)}): {date}"
        print(progress_msg)
        
        source_date_path = os.path.join(source_path, date)
        
        # 处理每个服务
        for service_idx, service in enumerate(services):
            task_counter += 1
            print(f"进度: {task_counter}/{total_tasks} - 处理服务: {service} (日期: {date})")
            
            target_date_path = os.path.join(dataset_target_dir, service, date)
            
            # 处理单个服务的单个日期数据
            process_single_service_date(source_date_path, target_date_path, service)
            
            # 主动释放内存
            gc.collect()
    
    print(f"{dataset_name.upper()}数据集处理完成")

def main():
    """主函数"""
    print(f"数据集重组任务开始 - 当前时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    start_time = time.time()
    
    # 获取路径信息
    paths = get_script_paths()
    
    # 打印路径信息
    print_paths(paths)
    
    # 确保目录存在
    ensure_directories(paths)
    
    # 处理GAIA数据集
    # process_dataset(paths["gaia_source_dir"], paths["target_dir"], "gaia")
    
    # 以下是处理其他数据集的代码，目前已注释掉
    
    # 处理AIOPS数据集
    # process_dataset(os.path.join(paths["source_dir"], "aiops"), paths["target_dir"], "aiops")
    
    # 处理OB数据集
    process_dataset(os.path.join(paths["source_dir"], "ob"), paths["target_dir"], "ob")
    
    # 处理TT数据集
    # process_dataset(os.path.join(paths["source_dir"], "tt"), paths["target_dir"], "tt")
    
    # 计算执行时间
    elapsed_time = time.time() - start_time
    hours, remainder = divmod(elapsed_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    print(f"\n数据集处理完成! 总耗时: {int(hours)}小时 {int(minutes)}分钟 {int(seconds)}秒")
    print(f"结束时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        logger.exception(f"执行过程中遇到错误: {e}")
        print(f"错误: {e}")