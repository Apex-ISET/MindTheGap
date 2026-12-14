#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import pandas as pd
import re

def get_dir_size_gb(path):
    """递归计算目录的总大小（GB）"""
    total_size_bytes = 0
    try:
        for dirpath, _, filenames in os.walk(path):
            for f in filenames:
                fp = os.path.join(dirpath, f)
                if not os.path.islink(fp):
                    total_size_bytes += os.path.getsize(fp)
    except FileNotFoundError:
        print(f"  [Warning] Directory not found for size calculation: {path}")
        return 0
    return total_size_bytes / (1024**3)

def classify_names(all_names, dataset_name):
    """
    根据数据集的特定命名规则，将一组名称分类为服务和实例。
    """
    services = set()
    instances = set()

    # --- AIOps Dataset Rules ---
    if dataset_name == 'aiops':
        # 实例: 任何以'-[数字]'结尾的名称 (e.g., productcatalogservice-0, productcatalogservice2-0)
        # 服务: 实例的前缀部分，以及所有不符合实例模式的名称
        for name in all_names:
            instance_match = re.match(r'^(.*)-([0-9]+)$', name)
            if instance_match:
                instances.add(name)
                services.add(instance_match.group(1)) # 添加基础服务名
            else:
                services.add(name) # 不匹配的都是服务

    # --- OB & TT Datasets Rules (Kubernetes) ---
    elif dataset_name in ['ob', 'tt']:
        # 实例: K8s pod name (e.g., ts-auth-service-7f8d7d756d-kzp47)
        # 服务: pod name的前缀部分
        for name in all_names:
            # 匹配 service-name-<hash>-<hash> 或 service-name-<hash>
            k8s_match = re.match(r'^(.*?)-[a-f0-9]{5,}-[a-z0-9]{5,}$', name) or \
                        re.match(r'^(.*?)-[a-f0-9]{8,}$', name)
            if k8s_match:
                base_service = k8s_match.group(1)
                # 有时基础服务名也以哈希结尾，修正这种情况
                base_service = re.sub(r'-[a-f0-9]{5,}$', '', base_service)
                instances.add(name)
                services.add(base_service)
            else:
                services.add(name)
    
    # --- new_GAIA Dataset Rules ---
    elif dataset_name == 'new_GAIA':
        # 预处理: 移除IP式前缀 (e.g., 0.0.0.1.webservice1 -> webservice1)
        processed_names = {re.sub(r'^\d{1,3}(\.\d{1,3}){3}\.', '', name) for name in all_names}
        
        # 服务: 纯字母 (e.g., dbservice, webservice)
        # 实例: 服务名 + 数字 (e.g., dbservice1, webservice2)
        for name in processed_names:
            # 检查是否为实例
            instance_match = re.match(r'^([a-zA-Z]+)([0-9]+)$', name)
            if instance_match:
                instances.add(name)
                services.add(instance_match.group(1)) # 添加对应的基础服务
            else:
                # 否则认为是服务 (e.g., dbservice, zookeeper, redis)
                services.add(name)
    
    # --- Fallback for any other dataset ---
    else:
        # 使用一个通用的、类似于aiops的规则作为后备
        for name in all_names:
            if re.search(r'-[0-9]+$', name) or re.search(r'-[a-f0-9]{5,}', name):
                instances.add(name)
            else:
                services.add(name)

    # 最终净化：确保没有任何一个名称同时存在于两个列表中
    final_instances = sorted(list(instances - services))
    final_services = sorted(list(services))
    
    return final_services, final_instances


def summarize_dataset(dataset_path):
    """
    总结单个数据集的基本信息。
    """
    dataset_name = os.path.basename(dataset_path)
    print(f"--- Analyzing Dataset: {dataset_name} ---")

    if not os.path.isdir(dataset_path):
        print(f"  [Error] Dataset directory not found: {dataset_path}\n"); return

    try:
        date_folders = sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])
        num_days = len(date_folders)
    except FileNotFoundError: date_folders, num_days = [], 0
    
    if num_days == 0: print("  No date folders found in this dataset.\n"); return

    all_fault_types, total_fault_samples = set(), 0
    all_collected_names = set()

    print("  Collecting all names from data files...")
    for i, day_folder in enumerate(date_folders, 1):
        print(f"  - Processing day {i}/{num_days}: {day_folder}")
        day_path = os.path.join(dataset_path, day_folder)

        # 1. GroundTruth
        gt_path = os.path.join(day_path, 'groundtruth.csv')
        if os.path.exists(gt_path):
            try:
                df_gt = pd.read_csv(gt_path)
                total_fault_samples += len(df_gt)
                all_fault_types.update(df_gt['anomaly_type'].dropna().unique())
                all_collected_names.update(s for s in df_gt['service'].dropna().unique() if s.strip())
                all_collected_names.update(i for i in df_gt['instance'].dropna().unique() if i.strip())
            except Exception as e: print(f"    [Warning] Could not process {gt_path}: {e}")

        # 2. Metric
        metric_path = os.path.join(day_path, 'metric')
        if os.path.isdir(metric_path):
            for metric_file in os.listdir(metric_path):
                if metric_file.endswith('.csv'):
                    try:
                        df_metric = pd.read_csv(os.path.join(metric_path, metric_file), usecols=['cmdb_id'], low_memory=False)
                        all_collected_names.update(i for i in df_metric['cmdb_id'].dropna().unique() if i.strip())
                    except Exception: pass

        # 3. Log
        log_path = os.path.join(day_path, 'log', 'log.csv')
        if os.path.exists(log_path):
            try:
                df_log = pd.read_csv(log_path, usecols=['service'], low_memory=False)
                all_collected_names.update(i for i in df_log['service'].dropna().unique() if i.strip())
            except Exception: pass

        # 4. Trace
        trace_path = os.path.join(day_path, 'trace', 'trace.csv')
        if os.path.exists(trace_path):
            try:
                df_trace = pd.read_csv(trace_path, usecols=['service_name'], low_memory=False)
                all_collected_names.update(s for s in df_trace['service_name'].dropna().unique() if s.strip())
            except Exception: pass

    # 使用新的分类器进行分类
    print("  Applying dataset-specific rules to classify names...")
    final_services, final_instances = classify_names(all_collected_names, dataset_name)
    
    print("  Calculating total directory size...")
    total_gb = get_dir_size_gb(dataset_path)
    
    # 打印最终总结
    print("\n  --- Summary Report ---")
    print(f"  故障类型 ({len(all_fault_types)} 种):")
    if all_fault_types:
        for f_type in sorted(list(all_fault_types)): print(f"    - {f_type}")
    else: print("    - 未找到故障类型信息")

    print(f"\n  服务数量: {len(final_services)} 个")
    if final_services: print(f"    - 列表: {final_services}")
    
    print(f"\n  实例/节点数量: {len(final_instances)} 个")
    if final_instances: print(f"    - 列表: {final_instances}")

    print(f"\n  数据量 / 天数:")
    print(f"    - 总大小: {total_gb:.2f} GB")
    print(f"    - 总天数: {num_days} 天")

    print(f"\n  故障样本数:")
    print(f"    - 共注入 {total_fault_samples} 次故障")
    print("-" * (25 + len(dataset_name)) + "\n")


if __name__ == "__main__":
    import sys
    dataset_base_dirs = sys.argv[1:] or [
        'datasets/NewDataset/aiops',
        'datasets/NewDataset/ob',
        'datasets/NewDataset/tt',
        'datasets/new_GAIA',
    ]

    print("=========================================")
    print("      数据集基本信息统计脚本 (v3)")
    print("=========================================\n")

    for path in dataset_base_dirs:
        summarize_dataset(path)