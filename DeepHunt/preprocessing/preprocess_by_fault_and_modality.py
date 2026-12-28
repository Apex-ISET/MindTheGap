"""
按故障类型和模态组合预处理 new_GAIA 数据

功能:
1. 从原始 new_GAIA 数据中按故障类型分类
2. 为每种故障类型创建 7 个模态组合版本
3. 生成对应的 cases.csv, feature_dimensions.json, samples 等

使用方法:
    python preprocess_by_fault_and_modality.py
"""

import json
import pickle
import os
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import torch
import dgl

# ============================================================================
# 配置部分
# ============================================================================

# 原始数据路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ORIGINAL_DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'new_GAIA')
ORIGINAL_CASES_FILE = os.path.join(ORIGINAL_DATA_DIR, 'cases.csv')
ORIGINAL_SAMPLES_FILE = os.path.join(ORIGINAL_DATA_DIR, 'samples/samples.pkl')
ORIGINAL_EDGES_FILE = os.path.join(ORIGINAL_DATA_DIR, 'edges.json')
ORIGINAL_FEATURE_DIMS_FILE = os.path.join(ORIGINAL_DATA_DIR, 'feature_dimensions.json')
ORIGINAL_GRAPHS_INFO_DIR = os.path.join(ORIGINAL_DATA_DIR, 'graphs_info')

# 输出数据路径（按故障类型分类）
OUTPUT_ROOT_DIR = os.path.join(PROJECT_ROOT, 'data', 'new_GAIA_by_fault')

# 7 种模态组合定义
MODALITY_COMBINATIONS = {
    'TML_all_modalities': ['trace', 'metric', 'log'],
    'TL_trace_log': ['trace', 'log'],
    'ML_metric_log': ['metric', 'log'],
    'TM_trace_metric': ['trace', 'metric'],
    'T_trace_only': ['trace'],
    'M_metric_only': ['metric'],
    'L_log_only': ['log']
}

# ============================================================================
# 工具函数
# ============================================================================

def load_cases(cases_file: str) -> pd.DataFrame:
    """加载 cases.csv 文件"""
    df = pd.read_csv(cases_file)
    print(f"✓ 加载 cases.csv: {len(df)} 条记录")
    return df

def get_fault_types(cases_df: pd.DataFrame) -> List[str]:
    """获取所有故障类型"""
    fault_types = cases_df['failure_type'].unique()
    # 清理故障类型（移除括号）
    fault_types = [ft.strip('[]') for ft in fault_types]
    return sorted(list(set(fault_types)))

def load_original_samples(samples_file: str) -> List:
    """加载原始 samples.pkl"""
    print(f"加载原始 samples.pkl...")
    samples = torch.load(samples_file)
    print(f"✓ 加载完成: {len(samples)} 条样本")
    return samples

def load_feature_dimensions(dims_file: str) -> Dict:
    """加载特征维度信息"""
    with open(dims_file, 'r') as f:
        dims = json.load(f)
    print(f"✓ 加载特征维度: {dims}")
    return dims

def load_edges(edges_file: str) -> List:
    """加载边信息"""
    with open(edges_file, 'r') as f:
        edges = json.load(f)
    print(f"✓ 加载边信息: {len(edges[0])} 条边")
    return edges

def create_feature_dimensions(
    original_dims: Dict,
    modality_combination: List[str]
) -> Dict:
    """根据模态组合创建特征维度信息"""
    new_dims = {
        'metric_dim': 0,
        'log_dim': 0,
        'trace_dim': 0,
        'total_dim': 0
    }
    
    # 定义模态顺序（保持与原始数据一致）
    modality_order = ['metric', 'log', 'trace']
    
    total_dim = 0
    for modality in modality_order:
        modality_key = f"{modality}_dim"
        if modality in modality_combination and modality_key in original_dims:
            new_dims[modality_key] = original_dims[modality_key]
            total_dim += original_dims[modality_key]
    
    new_dims['total_dim'] = total_dim
    return new_dims

def filter_samples_by_fault_type(
    samples: List,
    cases_df: pd.DataFrame,
    fault_type: str,
    modality_combination: List[str],
    original_dims: Dict
) -> Tuple[List, pd.DataFrame]:
    """
    根据故障类型和模态组合过滤样本
    
    samples 结构: [ts, graph, feature_tensor]
    feature_tensor 结构: [metric_features(183), log_features(768), trace_features(10)]
    
    流程:
    1. 为每个故障时间戳找最接近的样本时间戳（在 5 分钟内）
    2. 根据模态组合筛选特征维度
    3. 返回过滤后的样本
    """
    # 获取该故障类型的 timestamp
    fault_cases = cases_df[cases_df['failure_type'] == f"[{fault_type}]"]
    fault_timestamps = list(fault_cases['timestamp'].values)
    
    print(f"  处理故障类型 '{fault_type}': {len(fault_timestamps)} 条故障案例")
    
    # 构建时间戳到样本索引的映射
    TIME_WINDOW = 300  # 5 分钟内最接近的样本
    
    matched_indices = set()
    for fault_ts in fault_timestamps:
        best_diff = float('inf')
        best_idx = None
        
        # 线性搜索找最接近的样本
        for sample_idx, sample_data in enumerate(samples):
            sample_ts = sample_data[0]
            diff = abs(sample_ts - fault_ts)
            
            if diff < best_diff:
                best_diff = diff
                best_idx = sample_idx
        
        # 如果在时间窗口内，则使用这个样本
        if best_idx is not None and best_diff <= TIME_WINDOW:
            matched_indices.add(best_idx)
    
    print(f"    匹配到 {len(matched_indices)}/{len(fault_timestamps)} 个故障时间戳的样本")
    
    filtered_samples = []
    feature_slice_map = _get_feature_slices(modality_combination, original_dims)
    
    for sample_idx in sorted(matched_indices):
        sample_data = samples[sample_idx]
        ts, graph, feature_tensor = sample_data[0], sample_data[1], sample_data[2]
        
        # 根据模态组合筛选特征
        selected_features = []
        for modality in ['metric', 'log', 'trace']:
            if modality in modality_combination and modality in feature_slice_map:
                slice_obj = feature_slice_map[modality]
                selected_features.append(feature_tensor[:, slice_obj])
        
        # 拼接选中的特征
        if selected_features:
            new_feature_tensor = torch.cat(selected_features, dim=-1)
        else:
            new_feature_tensor = torch.zeros((feature_tensor.shape[0], 0))
        
        filtered_samples.append([ts, graph, new_feature_tensor])
    
    print(f"    保留了 {len(filtered_samples)} 条样本 (总共 {len(samples)} 条)")
    return filtered_samples, fault_cases

def _get_feature_slices(modality_combination: List[str], original_dims: Dict) -> Dict:
    """
    获取特征切片
    假设特征顺序为: [metric_features, log_features, trace_features]
    """
    # 原始维度
    metric_dim = original_dims.get('metric_dim', 183)
    log_dim = original_dims.get('log_dim', 768)
    trace_dim = original_dims.get('trace_dim', 10)
    
    feature_slices = {}
    offset = 0
    
    for modality in ['metric', 'log', 'trace']:
        if modality == 'metric':
            dim = metric_dim
        elif modality == 'log':
            dim = log_dim
        else:  # trace
            dim = trace_dim
        
        if modality in modality_combination:
            feature_slices[modality] = slice(offset, offset + dim)
        
        offset += dim
    
    return feature_slices

def setup_fault_type_directory(
    fault_type: str,
    output_root: str
) -> str:
    """创建故障类型目录"""
    fault_dir = os.path.join(output_root, fault_type)
    os.makedirs(fault_dir, exist_ok=True)
    return fault_dir

def setup_modality_directory(
    fault_dir: str,
    modality_name: str
) -> str:
    """创建模态组合子目录"""
    modality_dir = os.path.join(fault_dir, modality_name)
    os.makedirs(modality_dir, exist_ok=True)
    return modality_dir

def save_samples(samples: List, output_path: str):
    """保存 samples.pkl (使用 torch.save 确保兼容性)"""
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    
    torch.save(samples, output_path)
    print(f"  ✓ 保存 samples: {output_path} ({len(samples)} 条样本)")

def copy_graph_files(src_dir: str, dest_dir: str):
    """复制图相关的文件（如 edges.json, graphs_info/）"""
    import shutil
    
    # 复制 edges.json
    src_edges = os.path.join(src_dir, 'edges.json')
    if os.path.exists(src_edges):
        dest_edges = os.path.join(dest_dir, 'edges.json')
        shutil.copy(src_edges, dest_edges)
    
    # 复制整个 graphs_info 目录
    src_graphs_info = os.path.join(src_dir, 'graphs_info')
    if os.path.isdir(src_graphs_info):
        dest_graphs_info = os.path.join(dest_dir, 'graphs_info')
        # 移除目标目录如果存在
        if os.path.exists(dest_graphs_info):
            shutil.rmtree(dest_graphs_info)
        # 复制整个目录
        shutil.copytree(src_graphs_info, dest_graphs_info)

# ============================================================================
# 主函数
# ============================================================================

def main():
    print("="*80)
    print("按故障类型和模态组合预处理 new_GAIA 数据")
    print("="*80)
    
    # 1. 加载原始数据
    print("\n[步骤 1] 加载原始数据...")
    cases_df = load_cases(ORIGINAL_CASES_FILE)
    original_samples = load_original_samples(ORIGINAL_SAMPLES_FILE)
    original_dims = load_feature_dimensions(ORIGINAL_FEATURE_DIMS_FILE)
    original_edges = load_edges(ORIGINAL_EDGES_FILE)
    
    # 2. 获取故障类型
    print("\n[步骤 2] 获取故障类型...")
    fault_types = get_fault_types(cases_df)
    print(f"✓ 发现 {len(fault_types)} 种故障类型: {fault_types}")
    
    # 3. 对每个故障类型进行处理
    print("\n[步骤 3] 处理每个故障类型和模态组合...")
    print(f"将生成 {len(fault_types)} × {len(MODALITY_COMBINATIONS)} = {len(fault_types) * len(MODALITY_COMBINATIONS)} 个数据集")
    
    for fault_type in fault_types:
        print(f"\n{'='*60}")
        print(f"处理故障类型: {fault_type}")
        print(f"{'='*60}")
        
        fault_dir = setup_fault_type_directory(fault_type, OUTPUT_ROOT_DIR)
        
        # 首先保存故障类型级别的 cases.csv
        fault_cases_df = cases_df[cases_df['failure_type'] == f"[{fault_type}]"]
        cases_output = os.path.join(fault_dir, 'cases.csv')
        fault_cases_df.to_csv(cases_output, index=False)
        print(f"✓ 保存 cases.csv: {len(fault_cases_df)} 条记录")
        
        # 对每个模态组合创建子目录
        for modality_name, modality_combo in MODALITY_COMBINATIONS.items():
            print(f"\n  [{modality_name}] {modality_combo}")
            
            modality_dir = setup_modality_directory(fault_dir, modality_name)
            
            # 1. 生成特征维度信息
            new_dims = create_feature_dimensions(original_dims, modality_combo)
            dims_output = os.path.join(modality_dir, 'feature_dimensions.json')
            with open(dims_output, 'w') as f:
                json.dump(new_dims, f, indent=4)
            print(f"    ✓ feature_dimensions.json: metric={new_dims['metric_dim']}, log={new_dims['log_dim']}, trace={new_dims['trace_dim']}, total={new_dims['total_dim']}")
            
            # 2. 过滤和转换 samples
            filtered_samples, _ = filter_samples_by_fault_type(
                original_samples,
                cases_df,
                fault_type,
                modality_combo,
                original_dims
            )
            
            # 3. 保存 samples
            samples_output = os.path.join(modality_dir, 'samples/samples.pkl')
            save_samples(filtered_samples, samples_output)
            
            # 4. 复制图相关的文件
            copy_graph_files(ORIGINAL_DATA_DIR, modality_dir)
            print(f"    ✓ 复制 edges.json 和 graphs_info/")
            
            # 5. 复制 cases.csv 到模态目录
            modality_cases_output = os.path.join(modality_dir, 'cases.csv')
            fault_cases_df.to_csv(modality_cases_output, index=False)
    
    print("\n" + "="*80)
    print("✓ 预处理完成！")
    print("="*80)
    print(f"\n生成的数据集位置: {OUTPUT_ROOT_DIR}")
    print(f"结构: {OUTPUT_ROOT_DIR}/[故障类型]/[模态名称]/")
    print(f"  - cases.csv")
    print(f"  - feature_dimensions.json")
    print(f"  - samples/samples.pkl")
    print(f"  - edges.json")
    print(f"  - graphs_info/")


if __name__ == "__main__":
    main()
