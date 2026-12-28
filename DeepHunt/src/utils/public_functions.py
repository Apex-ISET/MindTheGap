import time
import json
import pandas as pd
import os
import pickle
import numpy as np
import torch  # <-- 核心修改：新增 torch 导入

def load_json(filepath):
    with open(filepath, 'r') as f:
        data = json.load(f)
    return data

def date2ts(date_str):
    return int(time.mktime(time.strptime(date_str, '%Y-%m-%d')))

def load_feats(f_name, filedir):
    return pd.read_csv(os.path.join(filedir, f_name))


def clean_samples(samples, fill_value=0.0, report=False):
    """Replace NaN/Inf values in sample feature tensors."""
    bad_sample_count = 0
    total_replaced = 0
    for i, sample in enumerate(samples):
        if len(sample) < 3 or not isinstance(sample[2], torch.Tensor):
            continue
        feats = sample[2]
        mask = torch.isnan(feats) | torch.isinf(feats)
        if mask.any():
            bad_sample_count += 1
            count = int(mask.sum().item())
            total_replaced += count
            samples[i][2] = torch.nan_to_num(feats, nan=fill_value, posinf=fill_value, neginf=fill_value)
            if report:
                print(f"样本 {i} 存在 {count} 个 NaN/Inf, 已替换为 {fill_value}。")
    if total_replaced > 0:
        print(f"清洗完成: {bad_sample_count} 个样本包含 NaN/Inf，替换总数 {total_replaced}。")
    else:
        print("清洗完成: 未发现 NaN/Inf。")
    return samples

# ==============================================================================
# 核心修改区域: 适配由 torch.save() 创建的样本文件
# ==============================================================================
def load_samples(filedir):
    """
    Load train and test samples.
    
    修改说明: 
    - 使用 torch.load() 替代 pickle.load() 来读取样本文件。
    - 这是为了兼容新版数据处理脚本中，使用 torch.save() 进行性能优化的保存方式。
    """
    test_path = os.path.join(filedir, 'test_samples.pkl')
    train_path = os.path.join(filedir, 'train_samples.pkl')
    
    print(f"正在从 {test_path} 加载测试样本 (使用 torch.load)...")
    # --- 原有代码 ---
    # with open(os.path.join(filedir, 'test_samples.pkl'), 'rb') as f:
    #     test_samples = pickle.load(f)
    # --- 修改后代码 ---
    test_samples = torch.load(test_path)

    print(f"正在从 {train_path} 加载训练样本 (使用 torch.load)...")
    train_samples = torch.load(train_path)
    
    print("正在清洗样本中的 NaN/Inf...")
    train_samples = clean_samples(train_samples, fill_value=0.0, report=False)
    test_samples = clean_samples(test_samples, fill_value=0.0, report=False)
    print("样本加载完成。")
    return train_samples, test_samples

# ==============================================================================
# (以下函数保持不变)
# ==============================================================================
def load_init(filedir):
    try:
        with open(os.path.join(filedir, 'call_edges.pkl'), 'rb') as f:
            call_info = pickle.load(f)
    except:
        call_info = []
    try:
        with open(os.path.join(filedir, 'host_edges.pkl'), 'rb') as f:
            host_pairs = pickle.load(f)
    except:
        host_pairs = []
    with open(os.path.join(filedir, 'node_hash.pkl'), 'rb') as f:
        node_hash = pickle.load(f)
    host_pods, host_nodes = [], []
    for pair in host_pairs:
        host_pods.append(node_hash[pair.split('.')[1]])
        host_nodes.append(node_hash[pair.split('.')[0]])
    callers, callees = [], []
    for caller, callee in sorted(call_info):
        if caller == '#':
            continue
        callers.append(node_hash[caller])
        callees.append(node_hash[callee])
    
    # --- 对 load_init 的一个健壮性修正 ---
    # 确保 vecs_i 和 vecs_j 不会因为数据为空而报错
    vecs_i_list = list(host_nodes) + list(host_pods) + list(node_hash.keys()) + list(callers)
    vecs_j_list = list(host_pods) + list(host_nodes) + list(node_hash.keys()) + list(callees)

    if not vecs_i_list or not vecs_j_list:
        vecs_i, vecs_j = [], []
    else:
        # 使用 numpy.concatenate 可能更高效，但为了保持原逻辑，这里用列表拼接
        vecs_i = np.concatenate([host_nodes, host_pods, list(node_hash.keys()), callers])
        vecs_j = np.concatenate([host_pods, host_nodes, list(node_hash.keys()), callees])
        # 使用集合去重
        unique_pairs = set(zip(vecs_i, vecs_j))
        if unique_pairs:
            vecs_i, vecs_j = zip(*unique_pairs)
        else:
            vecs_i, vecs_j = [], []

    return node_hash, vecs_i, vecs_j