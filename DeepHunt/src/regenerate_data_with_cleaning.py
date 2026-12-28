#!/usr/bin/env python3
"""
改进的预处理脚本：清理 NaN 数据并重新生成按故障类型分类的数据集
"""

import argparse
import json
import pickle
import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import torch
import dgl
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, 'src')
sys.path.insert(0, SRC_DIR)
from utils.public_functions import clean_samples

# ============================================================================
# 配置
# ============================================================================

# 按需切换数据集目录名: new_GAIA / aiops / ob / tt_dataset
ORIGINAL_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'ob')

ORIGINAL_CASES_FILE = os.path.join(ORIGINAL_DATA_DIR, 'cases.csv')
ORIGINAL_SAMPLES_FILE = os.path.join(ORIGINAL_DATA_DIR, 'samples/samples.pkl')
ORIGINAL_EDGES_FILE = os.path.join(ORIGINAL_DATA_DIR, 'edges.json')
ORIGINAL_FEATURE_DIMS_FILE = os.path.join(ORIGINAL_DATA_DIR, 'feature_dimensions.json')
ORIGINAL_GRAPHS_INFO_DIR = os.path.join(ORIGINAL_DATA_DIR, 'graphs_info')

# 输出根目录（未指定 --output-root 时使用）
OUTPUT_ROOT_DIR = os.path.join(PROJECT_ROOT, 'data', 'ob_by_fault')

MODALITY_COMBINATIONS = {
    'TML_all_modalities': ['metric', 'trace', 'log'],
    'TL_trace_log': ['trace', 'log'],
    'ML_metric_log': ['metric', 'log'],
    'TM_trace_metric': ['metric', 'trace'],
    'T_trace_only': ['trace'],
    'M_metric_only': ['metric'],
    'L_log_only': ['log']
}

# ============================================================================
# 核心函数
# ============================================================================

def load_cases(cases_file: str) -> pd.DataFrame:
    """加载 cases.csv"""
    df = pd.read_csv(cases_file)
    print(f"✓ 加载 cases.csv: {len(df)} 条记录")
    return df

def load_samples_with_cleaning(samples_file: str, nan_policy: str = 'fill_zero') -> List:
    """加载样本并按策略决定是否预先清理 NaN"""
    print(f"加载原始样本: {samples_file}")
    try:
        samples = torch.load(samples_file)
    except:
        with open(samples_file, 'rb') as f:
            samples = pickle.load(f)
    
    print(f"✓ 加载完成: {len(samples)} 条样本")
    
    original_count = sum(1 for s in samples if len(s) > 2 and torch.isnan(s[2]).any())
    print(f"原始样本中包含 NaN 的条目: {original_count}")

    if nan_policy == 'fill_zero':
        print("清理 NaN 值 (fill_zero)...")
        samples = clean_samples(samples, fill_value=0.0, report=False)
    else:
        print("保留原始 NaN 信息，稍后按 drop 策略删除样本")
    
    return samples

def load_feature_dimensions(dims_file: str) -> Dict:
    """加载特征维度"""
    with open(dims_file, 'r') as f:
        dims = json.load(f)
    return dims

def load_edges(edges_file: str) -> List:
    """加载边"""
    with open(edges_file, 'r') as f:
        edges = json.load(f)
    return edges

def get_fault_types(cases_df: pd.DataFrame) -> List[str]:
    """获取所有故障类型"""
    fault_types = cases_df['failure_type'].unique()
    fault_types = [ft.strip('[]') for ft in fault_types]
    return sorted(list(set(fault_types)))

def filter_samples_by_fault_type(
    cases_df: pd.DataFrame,
    samples: List,
    fault_type: str
) -> Tuple[pd.DataFrame, List]:
    """按故障类型过滤 cases 和 samples，并保持一一对应关系"""
    mask = cases_df['failure_type'].str.strip('[]') == fault_type
    filtered_cases = cases_df[mask].reset_index(drop=True)

    # 收集该故障类型的时间戳
    fault_timestamps = list(filtered_cases['timestamp'].values)

    # 时间窗口（秒）: 5 分钟
    TIME_WINDOW = 300
    matched_indices = []
    used_indices = set()

    for fault_ts in fault_timestamps:
        best_diff = float('inf')
        best_idx = None
        for sample_idx, sample_data in enumerate(samples):
            if sample_idx in used_indices:
                continue
            sample_ts = sample_data[0]
            diff = abs(sample_ts - fault_ts)
            if diff < best_diff:
                best_diff = diff
                best_idx = sample_idx
        if best_idx is not None and best_diff <= TIME_WINDOW:
            matched_indices.append(best_idx)
            used_indices.add(best_idx)
        else:
            matched_indices.append(None)

    # 仅保留匹配上的样本对
    kept_case_rows = []
    kept_samples = []
    for case_idx, sample_idx in enumerate(matched_indices):
        if sample_idx is not None:
            kept_case_rows.append(filtered_cases.iloc[case_idx])
            kept_samples.append(samples[sample_idx])

    filtered_cases = pd.DataFrame(kept_case_rows).reset_index(drop=True)
    return filtered_cases, kept_samples

def extract_features_for_modality(
    samples: List,
    feature_slices: Dict
) -> List:
    """为指定模态提取特征"""
    extracted_samples = []
    
    for ts, g, feats in samples:
        # 提取指定模态的特征
        feature_list = []
        for modality in ['metric', 'trace', 'log']:
            if modality in feature_slices:
                s = feature_slices[modality]
                feature_list.append(feats[:, s])
        
        # 合并特征
        if feature_list:
            combined_feats = torch.cat(feature_list, dim=1)
            extracted_samples.append((ts, g, combined_feats))
    
    return extracted_samples

def create_feature_slices(
    original_dims: Dict,
    modality_combination: List[str]
) -> Dict:
    """创建特征切片索引"""
    metric_dim = original_dims['metric_dim']
    trace_dim = original_dims['trace_dim']
    log_dim = original_dims['log_dim']
    
    feature_slices = {}
    offset = 0
    
    # 原始特征顺序：metric, trace, log
    if 'metric' in modality_combination:
        feature_slices['metric'] = slice(offset, offset + metric_dim)
        offset += metric_dim
    
    if 'trace' in modality_combination:
        feature_slices['trace'] = slice(offset, offset + trace_dim)
        offset += trace_dim
    
    if 'log' in modality_combination:
        feature_slices['log'] = slice(offset, offset + log_dim)
    
    return feature_slices

def create_feature_dimensions(
    original_dims: Dict,
    modality_combination: List[str]
) -> Dict:
    """创建新的特征维度信息"""
    new_dims = {
        'metric_dim': 0,
        'log_dim': 0,
        'trace_dim': 0,
        'total_dim': 0
    }
    
    # 保持模态组合中的维度
    if 'metric' in modality_combination:
        new_dims['metric_dim'] = original_dims['metric_dim']
    
    if 'log' in modality_combination:
        new_dims['log_dim'] = original_dims['log_dim']
    
    if 'trace' in modality_combination:
        new_dims['trace_dim'] = original_dims['trace_dim']
    
    new_dims['total_dim'] = sum([
        new_dims['metric_dim'],
        new_dims['log_dim'],
        new_dims['trace_dim']
    ])
    
    return new_dims

def drop_nan_samples_and_sync_cases(
    cases: pd.DataFrame,
    samples: List
) -> Tuple[pd.DataFrame, List, int]:
    """删除存在 NaN/Inf 的样本，并同步对应的案例行。"""
    kept_cases = []
    kept_samples = []
    removed_count = 0

    for case_row, sample in zip(cases.itertuples(index=False), samples):
        feats = sample[2]
        if torch.isnan(feats).any() or torch.isinf(feats).any():
            removed_count += 1
            continue
        kept_cases.append(case_row._asdict())
        kept_samples.append(sample)

    if kept_cases:
        kept_cases_df = pd.DataFrame(kept_cases)
    else:
        kept_cases_df = pd.DataFrame(columns=cases.columns)

    return kept_cases_df.reset_index(drop=True), kept_samples, removed_count


def save_samples(samples: List, output_path: str, nan_policy: str = 'fill_zero'):
    """保存样本"""
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)

    if nan_policy == 'fill_zero':
        samples = clean_samples(samples, fill_value=0.0, report=False)
    elif nan_policy == 'drop':
        # 确认保存前已经不存在 NaN/Inf
        bad = sum(1 for s in samples if len(s) > 2 and (torch.isnan(s[2]).any() or torch.isinf(s[2]).any()))
        if bad > 0:
            raise ValueError(f"drop 策略下仍有 {bad} 个含 NaN/Inf 的样本")

    torch.save(samples, output_path)
    print(f"  ✓ 保存 samples: {output_path} ({len(samples)} 条样本, nan_policy={nan_policy})")

def save_cases(cases: pd.DataFrame, output_path: str):
    """保存 cases.csv"""
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    
    cases.to_csv(output_path, index=False)
    print(f"  ✓ 保存 cases: {output_path} ({len(cases)} 条记录)")

def save_feature_dimensions(dims: Dict, output_path: str):
    """保存特征维度"""
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(dims, f, indent=2)
    print(f"  ✓ 保存特征维度: {output_path}")

def save_edges(edges: List, output_path: str):
    """保存边"""
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(edges, f, indent=2)
    print(f"  ✓ 保存边: {output_path}")

def copy_graph_files(src_dir: str, dest_dir: str):
    """复制图文件"""
    import shutil
    
    src_graphs_info = os.path.join(src_dir, 'graphs_info')
    dest_graphs_info = os.path.join(dest_dir, 'graphs_info')
    
    if os.path.isdir(src_graphs_info):
        if os.path.exists(dest_graphs_info):
            shutil.rmtree(dest_graphs_info)
        shutil.copytree(src_graphs_info, dest_graphs_info)
        print(f"  ✓ 复制图信息: {dest_graphs_info}")

# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='重新生成按故障类型分类的数据集，支持填0或删除 NaN。')
    parser.add_argument('--nan-policy', choices=['fill_zero', 'drop'], default='drop', help='NaN 处理策略')
    parser.add_argument('--fault-type', type=str, default=None, help='指定单个故障类型，默认处理所有故障')
    parser.add_argument('--modality', type=str, default=None, help='指定单个模态组合，默认处理所有模态')
    parser.add_argument('--output-root', type=str, default=None, help='输出根目录，默认根据 nan_policy 选择')
    args = parser.parse_args()

    nan_policy = args.nan_policy
    output_root = args.output_root
    if output_root is None:
        if nan_policy == 'drop':
            output_root = OUTPUT_ROOT_DIR + '_drop'
        else:
            output_root = OUTPUT_ROOT_DIR

    print("=" * 100)
    print(f"按故障类型和模态重新生成数据集（NaN 处理策略={nan_policy}）")
    print("=" * 100)
    
    # 1. 加载原始数据
    print("\n[1/6] 加载原始数据...")
    cases_df = load_cases(ORIGINAL_CASES_FILE)
    samples = load_samples_with_cleaning(ORIGINAL_SAMPLES_FILE, nan_policy=nan_policy)
    original_dims = load_feature_dimensions(ORIGINAL_FEATURE_DIMS_FILE)
    edges = load_edges(ORIGINAL_EDGES_FILE)
    
    print(f"特征维度: metric={original_dims['metric_dim']}, log={original_dims['log_dim']}, trace={original_dims['trace_dim']}")
    
    # 2. 获取故障类型
    print("\n[2/6] 获取故障类型...")
    fault_types = get_fault_types(cases_df)
    if args.fault_type is not None:
        fault_types = [args.fault_type]
    print(f"✓ 处理 {len(fault_types)} 个故障类型:")
    for ft in fault_types:
        print(f"  - {ft}")
    
    if args.modality is not None:
        modality_combos = {args.modality: MODALITY_COMBINATIONS[args.modality]}
    else:
        modality_combos = MODALITY_COMBINATIONS

    # 3. 按故障类型和模态生成数据
    print("\n[3/6] 按故障类型和模态生成数据...")
    total_experiments = len(fault_types) * len(modality_combos)
    current = 0
    
    for fault_type in fault_types:
        print(f"\n  处理故障类型: {fault_type}")
        
        # 过滤该故障类型的数据
        filtered_cases, filtered_samples = filter_samples_by_fault_type(
            cases_df, samples, fault_type
        )
        print(f"    -> {len(filtered_cases)} 条案例, {len(filtered_samples)} 条样本")
        
        # 创建故障类型目录
        fault_dir = os.path.join(output_root, fault_type)
        os.makedirs(fault_dir, exist_ok=True)
        
        # 为每种模态组合生成数据
        for modality_name, modality_combo in modality_combos.items():
            current += 1
            
            # 创建模态目录
            modality_dir = os.path.join(fault_dir, modality_name)
            os.makedirs(modality_dir, exist_ok=True)
            
            print(f"    [{current}/{total_experiments}] 生成 {modality_name}...")
            
            # 创建特征切片和维度
            feature_slices = create_feature_slices(original_dims, modality_combo)
            new_dims = create_feature_dimensions(original_dims, modality_combo)
            
            # 提取模态特征
            modality_samples = extract_features_for_modality(
                filtered_samples, feature_slices
            )

            # 删除 NaN 样本或填 0
            modality_cases = filtered_cases
            if nan_policy == 'drop':
                modality_cases, modality_samples, removed_count = drop_nan_samples_and_sync_cases(
                    filtered_cases, modality_samples
                )
                print(f"      - drop 策略: 删除 {removed_count} 个含 NaN/Inf 的样本")
            else:
                modality_samples = clean_samples(modality_samples, fill_value=0.0, report=False)

            # 保存数据
            samples_dir = os.path.join(modality_dir, 'samples')
            os.makedirs(samples_dir, exist_ok=True)
            
            save_samples(modality_samples, os.path.join(samples_dir, 'samples.pkl'), nan_policy=nan_policy)
            save_cases(modality_cases, os.path.join(modality_dir, 'cases.csv'))
            save_feature_dimensions(new_dims, os.path.join(modality_dir, 'feature_dimensions.json'))
            save_edges(edges, os.path.join(modality_dir, 'edges.json'))
            copy_graph_files(ORIGINAL_DATA_DIR, modality_dir)
    
    # 4. 验证生成的数据
    print("\n[4/6] 验证生成的数据...")
    sample_check_file = os.path.join(output_root, fault_types[0], 'TML_all_modalities', 'samples', 'samples.pkl')
    if os.path.exists(sample_check_file):
        try:
            test_samples = torch.load(sample_check_file)
            print(f"✓ 验证成功: 加载了 {len(test_samples)} 条样本")
            
            # 检查是否还有 NaN
            has_nan = False
            for i, (ts, g, feats) in enumerate(test_samples[:5]):
                if torch.isnan(feats).any():
                    has_nan = True
                    print(f"  ✗ 样本 {i} 仍包含 NaN！")
            
            if not has_nan:
                print("✓ 验证：所有样本都已清理，不包含 NaN")
        except Exception as e:
            print(f"✗ 验证失败: {e}")
    
    print("\n[5/6] 数据统计...")
    print(f"✓ 生成了 {total_experiments} 个数据集")
    print(f"  - 故障类型: {len(fault_types)}")
    print(f"  - 模态组合: {len(modality_combos)}")
    
    print("\n[6/6] 完成！")
    print("=" * 100)
    print("下一步：运行 python run_experiment_integrated.py 训练")
    print("=" * 100)

if __name__ == "__main__":
    main()
