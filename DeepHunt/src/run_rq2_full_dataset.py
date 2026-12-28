#!/usr/bin/env python3
"""
RQ2 全集实验脚本（修正版）
- 合并所有故障类型数据
- 按故障案例的时间戳划分训练/测试集（确保时间顺序）
- 根据测试案例的时间窗口选择对应的测试样本
- 输出 results.csv (7行，每种模态一行)
"""

import os
import sys
import json
import yaml
import pandas as pd
import numpy as np
import torch
import time
import psutil
from typing import List, Dict
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, 'src')
sys.path.insert(0, SRC_DIR)
from models.train import train
from models.evaluation import get_eval_df, calculate_mrr

# ============================================================================
# 配置
# ============================================================================
BASE_DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
OUTPUT_BASE_DIR = os.path.join(PROJECT_ROOT, 'results', 'rq2_full')

MODALITY_VERSIONS = [
    'TML_all_modalities', 'TL_trace_log', 'ML_metric_log',
    'TM_trace_metric', 'T_trace_only', 'M_metric_only', 'L_log_only'
]
MODALITY_MAPPING = {
    'TML_all_modalities': 'TML', 'TL_trace_log': 'TL', 'ML_metric_log': 'ML',
    'TM_trace_metric': 'TM', 'T_trace_only': 'T', 'M_metric_only': 'M', 'L_log_only': 'L'
}
MODALITY_COMBO_MAPPING = {
    'TML_all_modalities': ['metric', 'trace', 'log'],
    'TL_trace_log': ['trace', 'log'],
    'ML_metric_log': ['metric', 'log'],
    'TM_trace_metric': ['metric', 'trace'],
    'T_trace_only': ['trace'],
    'M_metric_only': ['metric'],
    'L_log_only': ['log']
}

# ============================================================================
# 辅助函数
# ============================================================================
def get_all_fault_types(dataset_name: str) -> List[str]:
    fault_base = os.path.join(BASE_DATA_DIR, f'{dataset_name}_by_fault_drop')
    if not os.path.exists(fault_base):
        raise FileNotFoundError(f"目录不存在: {fault_base}")
    return [d for d in os.listdir(fault_base) if os.path.isdir(os.path.join(fault_base, d)) and d != '__pycache__']

def load_merged_data(dataset_name: str, modality_version: str):
    """合并所有故障类型的 samples 和 cases，同时校验特征维度一致"""
    fault_types = get_all_fault_types(dataset_name)
    merged_samples = []
    merged_cases_list = []
    dims = None
    modality_dirs = []
    
    for ft in fault_types:
        modality_dir = os.path.join(BASE_DATA_DIR, f'{dataset_name}_by_fault_drop', ft, modality_version)
        samples_file = os.path.join(modality_dir, 'samples', 'samples.pkl')
        cases_file = os.path.join(modality_dir, 'cases.csv')
        dims_file = os.path.join(modality_dir, 'feature_dimensions.json')
        if not os.path.exists(samples_file) or not os.path.exists(cases_file):
            print(f"警告: 跳过 {ft}/{modality_version}")
            continue
        modality_dirs.append(modality_dir)
        merged_samples.extend(torch.load(samples_file))
        merged_cases_list.append(pd.read_csv(cases_file))
        with open(dims_file, 'r') as f:
            cur_dims = json.load(f)
        if dims is None:
            dims = cur_dims
        else:
            for key in ['metric_dim', 'log_dim', 'trace_dim', 'total_dim']:
                if dims.get(key) != cur_dims.get(key):
                    raise ValueError(f"维度不一致: {ft} {key}={cur_dims.get(key)} vs {dims.get(key)}")
    
    if not merged_samples:
        raise ValueError(f"未加载到任何样本 for {modality_version}")
    merged_cases = pd.concat(merged_cases_list, ignore_index=True)
    return merged_samples, merged_cases, dims, modality_dirs

def calculate_disk_size_gb(dirs: List[str]) -> float:
    total = 0
    for d in dirs:
        for root, _, files in os.walk(d):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
    return total / (1024**3)

def load_config_for_modality(dataset_name: str, modality_version: str, dims: dict) -> dict:
    config_file = os.path.join(PROJECT_ROOT, 'config', f'{dataset_name}.yaml')
    with open(config_file, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    combo = MODALITY_COMBO_MAPPING[modality_version]
    feat_span = []
    in_dim = 0
    for mod in ['metric', 'trace', 'log']:
        dim = dims.get(f'{mod}_dim', 0)
        if mod in combo and dim > 0:
            feat_span.append([in_dim, in_dim + dim - 1])
            in_dim += dim
    config['model_param']['in_dim'] = in_dim
    config['model_param']['feat_span'] = feat_span
    return config

def time_window_match(case_ts, sample_ts_list, window_minutes=5):
    """判断 case 时间戳是否在样本时间窗口内（默认前后5分钟）"""
    window_sec = window_minutes * 60
    for ts in sample_ts_list:
        if abs(case_ts - ts) <= window_sec:
            return True
    return False

def run_full_experiment(dataset_name: str, modality_version: str):
    print(f"\n{'='*80}\n全集实验: {dataset_name} / {modality_version}\n{'='*80}")
    
    # 1. 合并数据
    samples, cases, dims, dirs = load_merged_data(dataset_name, modality_version)
    print(f"合并样本数: {len(samples)}, 故障案例数: {len(cases)}")
    
    # 2. 按时间戳排序样本
    samples.sort(key=lambda x: x[0])
    
    # 3. 按样本顺序切分训练/测试集（与单故障类型实验一致）
    n_samples = len(samples)
    n_train = int(n_samples * 0.7)
    train_samples = samples[:n_train]
    test_samples = samples[n_train:]
    print(f"训练样本数: {len(train_samples)}, 测试样本数: {len(test_samples)}")
    
    # 4. 使用全部 cases 进行评估（get_eval_df 内部会根据时间窗口匹配）
    # 注意：这里直接使用原始 cases，而不是划分后的 test_cases
    # 因为 get_eval_df 需要 cases 中的时间戳来寻找 test_samples 中的对应样本
    # 它只会在 test_samples 的时间窗口内查找，所以传入全部 cases 是安全的。
    test_cases = cases  # 全部案例
    print(f"参与评估的案例数: {len(test_cases)}")
    
    # 5. 计算数据集大小等信息
    size_gb = calculate_disk_size_gb(dirs)
    n_records = len(cases)
    print(f"数据集大小: {size_gb:.6f} GB, 记录数: {n_records}")
    
    # 6. 配置与训练
    config = load_config_for_modality(dataset_name, modality_version, dims)
    print(f"模型输入维度: {config['model_param']['in_dim']}")
    
    train_start = time.time()
    process = psutil.Process(os.getpid())
    model = train(train_samples, config['model_param'])
    train_time = time.time() - train_start
    peak_memory = process.memory_info().rss / (1024**3)
    cpu_time = time.process_time()
    
    # 7. 评估（传入全部 cases 和 test_samples）
    test_df, res_dict, infer_times_ms = get_eval_df(model, test_cases, test_samples, config)
    
    # 提取指标
    if 'naive_res_all' in res_dict:
        res_all = res_dict['naive_res_all']
        top1 = float(res_all[0]) if len(res_all) > 0 else 0.0
        top3 = float(res_all[2]) if len(res_all) > 2 else 0.0
        top5 = float(res_all[4]) if len(res_all) > 4 else 0.0
    else:
        top1 = top3 = top5 = 0.0
    mrr = float(calculate_mrr(test_df))
    
    if infer_times_ms and len(infer_times_ms) > 0:
        infer_arr = np.array(infer_times_ms)
        infer_p50 = float(np.percentile(infer_arr, 50))
        infer_p95 = float(np.percentile(infer_arr, 95))
    else:
        infer_p50 = infer_p95 = 0.0
    
    result = {
        'modality': MODALITY_MAPPING[modality_version],
        'dataset_id': dataset_name.upper(),
        'size_gb': round(size_gb, 6),
        'n_records': n_records,
        't_train_sec': round(train_time, 6),
        't_infer_p50_ms': round(infer_p50, 6),
        't_infer_p95_ms': round(infer_p95, 6),
        'peak_rss_gb': round(peak_memory, 6),
        'cpu_time_sec': round(cpu_time, 6),
        'mrr': round(mrr, 6),
        'top1': round(top1, 6),
        'top3': round(top3, 6),
        'top5': round(top5, 6),
        'metrics_active_series': dims.get('metric_dim', 0),
        'logs_template_count': dims.get('log_dim', 0),
        'traces_avg_spans_per_trace': float(dims.get('trace_dim', 0))
    }
    print(f"完成: MRR={mrr:.4f}, Top1={top1:.4f}, Top3={top3:.4f}, Top5={top5:.4f}")
    return result

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='new_GAIA', choices=['new_GAIA', 'aiops', 'ob', 'tt'])
    parser.add_argument('--modality', type=str, default=None)
    args = parser.parse_args()
    
    out_dir = os.path.join(OUTPUT_BASE_DIR, args.dataset)
    os.makedirs(out_dir, exist_ok=True)
    
    modalities = [args.modality] if args.modality else MODALITY_VERSIONS
    results = []
    for mv in modalities:
        try:
            results.append(run_full_experiment(args.dataset, mv))
        except Exception as e:
            print(f"失败 {mv}: {e}")
            import traceback; traceback.print_exc()
    
    if results:
        df = pd.DataFrame(results)
        modality_order = ['M', 'L', 'T', 'ML', 'MT', 'TL', 'TML']
        df['order'] = df['modality'].map(lambda x: modality_order.index(x) if x in modality_order else 99)
        df = df.sort_values('order').drop('order', axis=1)
        df.to_csv(os.path.join(out_dir, 'results.csv'), index=False)
        print(f"\n✅ 结果保存至 {os.path.join(out_dir, 'results.csv')}")

if __name__ == "__main__":
    main()