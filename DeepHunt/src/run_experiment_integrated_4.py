"""
集成实验运行脚本: 为每个故障类型和模态组合运行完整的训练和评估
支持多个数据集: new_GAIA, aiops, ob, tt
"""

import os
import sys
import json
import pickle
import yaml
import pandas as pd
import numpy as np
import torch
import time
import psutil
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, List
import warnings
warnings.filterwarnings('ignore')

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, 'src')
sys.path.insert(0, SRC_DIR)

# ============================================================================
# 数据集配置 - 核心修改部分
# ============================================================================

# 各数据集的故障类型定义
DATASET_FAULT_TYPES = {
    'new_GAIA': [
        'access permission denied exception',
        'file moving program',
        'login failure',
        'memory_anomalies',
        'normal memory freed label'
    ],
    'aiops': [
        'k8s容器cpu负载',
        'k8s容器内存负载',
        'k8s容器进程中止',
        'k8s容器网络丢包',
        'k8s容器网络延迟',
        'k8s容器网络资源包损坏',
        'k8s容器网络资源包重复发送',
        'k8s容器读io负载',
        'k8s容器写io负载'
    ],
    'ob': [
        'cpu_consumed',
        'cpu_contention',
        'exception',
        'network_delay',
        'return'
    ],
    'tt': [
        'cpu_contention',
        'exception',
        'network_delay',
        'return'
    ]
}

# 模态组合定义（所有数据集通用）
MODALITY_VERSIONS = [
    'TML_all_modalities',
    'TL_trace_log',
    'ML_metric_log',
    'TM_trace_metric',
    'T_trace_only',
    'M_metric_only',
    'L_log_only'
]

MODALITY_MAPPING = {
    'TML_all_modalities': 'TML',
    'TL_trace_log': 'TL',
    'ML_metric_log': 'ML',
    'TM_trace_metric': 'TM',
    'T_trace_only': 'T',
    'M_metric_only': 'M',
    'L_log_only': 'L'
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

# 数据集的 feature_dimensions.json 中的字段映射（有些数据集字段名可能不同）
# 标准字段: metric_dim, log_dim, trace_dim
# 如果某些数据集缺少某个模态，对应维度为 0

# ============================================================================
# 类定义
# ============================================================================

class ExperimentMetrics:
    """收集和管理单个实验的指标"""
    
    def __init__(self, dataset_name: str, fault_type: str, modality_version: str):
        self.dataset_name = dataset_name
        self.fault_type = fault_type
        self.modality_version = modality_version
        self.modality_short = MODALITY_MAPPING[modality_version]
        
        # 基本信息
        self.owner = 'deephunt'
        self.method_id = 'DeepHunt'
        self.dataset_id = dataset_name.upper()
        self.seed = 2
        
        # 数据信息
        self.size_gb = 0.0
        self.n_records = 0
        
        # 时间指标
        self.t_preprocess_sec = 0.0
        self.t_train_sec = 0.0
        self.t_infer_p50_ms = 0.0
        self.t_infer_p95_ms = 0.0
        
        # 资源指标
        self.peak_rss_gb = 0.0
        self.cpu_time_sec = 0.0
        
        # 模型性能指标
        self.mrr = 0.0
        self.top1 = 0.0
        self.top3 = 0.0
        self.top5 = 0.0
        
        # 数据特征
        self.metrics_active_series = 0
        self.logs_template_count = 0
        self.traces_avg_spans_per_trace = 0.0
        
        # 时间戳和状态
        self.timestamp = datetime.now().isoformat()
        self.status = 'pending'
        self.error_msg = None
    
    def to_dict(self) -> dict:
        return {
            'owner': self.owner,
            'method_id': self.method_id,
            'dataset_id': self.dataset_id,
            'fault_type': self.fault_type,
            'modality': self.modality_short,
            'seed': self.seed,
            'size_gb': round(self.size_gb, 6),
            'n_records': self.n_records,
            't_preprocess_sec': round(self.t_preprocess_sec, 6),
            't_train_sec': round(self.t_train_sec, 6),
            't_infer_p50_ms': round(self.t_infer_p50_ms, 6),
            't_infer_p95_ms': round(self.t_infer_p95_ms, 6),
            'peak_rss_gb': round(self.peak_rss_gb, 6),
            'cpu_time_sec': round(self.cpu_time_sec, 6),
            'mrr': round(self.mrr, 6),
            'top1': round(self.top1, 6),
            'top3': round(self.top3, 6),
            'top5': round(self.top5, 6),
            'metrics_active_series': self.metrics_active_series,
            'logs_template_count': self.logs_template_count,
            'traces_avg_spans_per_trace': round(self.traces_avg_spans_per_trace, 5)
        }


def get_csv_headers() -> list:
    return [
        'owner', 'method_id', 'dataset_id', 'fault_type', 'modality', 'seed',
        'size_gb', 'n_records', 't_preprocess_sec', 't_train_sec',
        't_infer_p50_ms', 't_infer_p95_ms', 'peak_rss_gb', 'cpu_time_sec',
        'mrr', 'top1', 'top3', 'top5', 'metrics_active_series',
        'logs_template_count', 'traces_avg_spans_per_trace'
    ]


# ============================================================================
# 数据加载函数
# ============================================================================

def get_dataset_path(dataset_name: str, fault_type: str, modality_version: str) -> str:
    """获取数据集路径"""
    # 数据目录格式: {dataset_name}_by_fault_drop/{fault_type}/{modality_version}
    base_dir = os.path.join(PROJECT_ROOT, 'data', f'{dataset_name}_by_fault_drop')
    return os.path.join(base_dir, fault_type, modality_version)


def load_dataset_for_fault_modality(dataset_name: str, fault_type: str, modality_version: str):
    """加载特定数据集、故障类型和模态的数据"""
    dataset_path = get_dataset_path(dataset_name, fault_type, modality_version)
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"数据集不存在: {dataset_path}")
    
    # 加载 cases.csv
    cases_file = os.path.join(dataset_path, 'cases.csv')
    if not os.path.exists(cases_file):
        raise FileNotFoundError(f"cases.csv 不存在: {cases_file}")
    cases = pd.read_csv(cases_file)
    
    # 加载 samples.pkl
    samples_file = os.path.join(dataset_path, 'samples/samples.pkl')
    if not os.path.exists(samples_file):
        raise FileNotFoundError(f"samples.pkl 不存在: {samples_file}")
    samples = torch.load(samples_file)
    
    # 加载特征维度
    dims_file = os.path.join(dataset_path, 'feature_dimensions.json')
    if not os.path.exists(dims_file):
        raise FileNotFoundError(f"feature_dimensions.json 不存在: {dims_file}")
    with open(dims_file, 'r') as f:
        dims = json.load(f)
    
    # 加载 edges.json（可选，有些数据集可能没有）
    edges_file = os.path.join(dataset_path, 'edges.json')
    edges = None
    if os.path.exists(edges_file):
        with open(edges_file, 'r') as f:
            edges = json.load(f)
    
    return cases, samples, dims, edges


def get_dataset_info(dataset_name: str, fault_type: str, modality_version: str) -> Dict:
    """获取数据集统计信息"""
    dataset_path = get_dataset_path(dataset_name, fault_type, modality_version)
    
    # 文件大小
    total_size = 0
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            file_path = os.path.join(root, file)
            try:
                total_size += os.path.getsize(file_path)
            except OSError:
                pass
    
    size_gb = total_size / (1024**3)
    
    # 记录数
    cases_file = os.path.join(dataset_path, 'cases.csv')
    n_records = 0
    if os.path.exists(cases_file):
        cases = pd.read_csv(cases_file)
        n_records = len(cases)
    
    return {'size_gb': size_gb, 'n_records': n_records}


def load_config_for_modality(dataset_name: str, fault_type: str, modality_version: str) -> Dict:
    """加载配置文件"""
    config_file = os.path.join(PROJECT_ROOT, 'config', f'{dataset_name}.yaml')
    
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"配置文件不存在: {config_file}")
    
    with open(config_file, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    
    # 修改数据集路径
    dataset_path = get_dataset_path(dataset_name, fault_type, modality_version)
    config['path']['sample_dir'] = os.path.join(dataset_path, 'samples')
    config['path']['case_dir'] = os.path.join(dataset_path, 'cases.csv')
    config['path']['graph_dir'] = os.path.join(dataset_path, 'graphs_info')
    
    # 加载特征维度
    dims_file = os.path.join(dataset_path, 'feature_dimensions.json')
    with open(dims_file, 'r') as f:
        dims = json.load(f)
    
    # 根据模态组合设置特征维度
    modality_combo = MODALITY_COMBO_MAPPING[modality_version]
    
    feat_span = []
    in_dim = 0
    
    # 特征顺序: metric -> trace -> log（与原始数据生成顺序一致）
    for modality in ['metric', 'trace', 'log']:
        dim = dims.get(f'{modality}_dim', 0)
        if modality in modality_combo and dim > 0:
            feat_span.append([in_dim, in_dim + dim - 1])
            in_dim += dim
    
    config['model_param']['in_dim'] = in_dim
    config['model_param']['feat_span'] = feat_span
    
    return config


# ============================================================================
# 实验运行函数
# ============================================================================

def run_single_experiment(dataset_name: str, fault_type: str, modality_version: str, verbose: bool = True) -> ExperimentMetrics:
    """运行单个实验"""
    
    metrics = ExperimentMetrics(dataset_name, fault_type, modality_version)
    metrics.status = 'running'
    
    try:
        print(f"\n{'='*100}")
        print(f"实验: Dataset={dataset_name}, Fault={fault_type}, Modality={modality_version}")
        print(f"{'='*100}")
        
        # 1. 收集数据集信息
        print(f"\n[1/5] 收集数据集信息...")
        dataset_info = get_dataset_info(dataset_name, fault_type, modality_version)
        metrics.size_gb = dataset_info['size_gb']
        metrics.n_records = dataset_info['n_records']
        print(f"✓ 数据集大小: {metrics.size_gb:.6f} GB, 记录数: {metrics.n_records}")
        
        # 2. 加载数据集
        print(f"\n[2/5] 加载数据集...")
        preprocess_start = time.time()
        cases, samples, dims, edges = load_dataset_for_fault_modality(dataset_name, fault_type, modality_version)
        metrics.t_preprocess_sec = time.time() - preprocess_start
        
        print(f"✓ 加载完成: {len(cases)} 条案例, {len(samples)} 条样本")
        print(f"  特征维度: metric={dims.get('metric_dim',0)}, log={dims.get('log_dim',0)}, trace={dims.get('trace_dim',0)}")
        print(f"  预处理耗时: {metrics.t_preprocess_sec:.6f} 秒")
        
        # 3. 加载配置
        print(f"\n[3/5] 加载配置...")
        config = load_config_for_modality(dataset_name, fault_type, modality_version)
        in_dim = config['model_param']['in_dim']
        print(f"✓ 配置加载完成，模型输入维度: {in_dim}")
        
        # 4. 训练模型
        print(f"\n[4/5] 训练模型...")
        train_start = time.time()
        process = psutil.Process(os.getpid())
        
        # 分割训练/测试集
        n_samples = len(samples)
        n_train = int(n_samples * 0.7)
        train_samples = samples[:n_train]
        test_samples = samples[n_train:]
        
        print(f"  训练样本: {len(train_samples)}, 测试样本: {len(test_samples)}")
        
        # 训练
        from models.train import train
        model = train(train_samples, config['model_param'])
        
        metrics.t_train_sec = time.time() - train_start
        metrics.peak_rss_gb = process.memory_info().rss / (1024**3)
        metrics.cpu_time_sec = time.process_time()
        
        print(f"✓ 训练完成，耗时: {metrics.t_train_sec:.6f} 秒")
        print(f"  峰值内存: {metrics.peak_rss_gb:.6f} GB")
        
        # 5. 评估模型
        print(f"\n[5/5] 评估模型...")
        
        from models.evaluation import get_eval_df, evaluation, calculate_mrr
        
        test_df, res_dict, infer_times_ms = get_eval_df(model, cases, test_samples, config)
        
        # 提取指标
        if 'naive_res_all' in res_dict:
            res_all = res_dict['naive_res_all']
            metrics.top1 = float(res_all[0]) if len(res_all) > 0 else 0.0
            metrics.top3 = float(res_all[2]) if len(res_all) > 2 else 0.0
            metrics.top5 = float(res_all[4]) if len(res_all) > 4 else 0.0
        
        # 计算 MRR
        from models.evaluation import calculate_mrr as calc_mrr
        metrics.mrr = float(calc_mrr(test_df))
        
        # 推理时间统计
        if infer_times_ms and len(infer_times_ms) > 0:
            infer_arr = np.array(infer_times_ms)
            metrics.t_infer_p50_ms = float(np.percentile(infer_arr, 50))
            metrics.t_infer_p95_ms = float(np.percentile(infer_arr, 95))
        
        # 数据特征
        metrics.metrics_active_series = dims.get('metric_dim', 0)
        metrics.logs_template_count = dims.get('log_dim', 0)
        metrics.traces_avg_spans_per_trace = float(dims.get('trace_dim', 0))
        
        metrics.status = 'completed'
        
        print(f"✓ 评估完成")
        print(f"  MRR: {metrics.mrr:.6f}")
        print(f"  HR@1: {metrics.top1:.6f}, HR@3: {metrics.top3:.6f}, HR@5: {metrics.top5:.6f}")
        
        return metrics
        
    except Exception as e:
        print(f"✗ 实验失败: {e}")
        import traceback
        traceback.print_exc()
        metrics.status = 'failed'
        metrics.error_msg = str(e)
        return metrics


# ============================================================================
# 批量运行和报告生成
# ============================================================================

def run_all_experiments(dataset_name: str, fault_types: List[str] = None, modality_versions: List[str] = None, 
                        skip_failed: bool = False, resume_from: str = None) -> Dict[str, ExperimentMetrics]:
    """批量运行所有实验"""
    
    if fault_types is None:
        fault_types = DATASET_FAULT_TYPES.get(dataset_name, [])
    if modality_versions is None:
        modality_versions = MODALITY_VERSIONS
    
    if not fault_types:
        print(f"错误: 数据集 {dataset_name} 没有配置故障类型")
        return {}
    
    all_metrics = {}
    total = len(fault_types) * len(modality_versions)
    current = 0
    
    # 断点续跑支持
    completed_keys = set()
    if resume_from and os.path.exists(resume_from):
        try:
            existing_df = pd.read_csv(resume_from)
            completed_keys = set(existing_df['fault_type'] + '_' + existing_df['modality'])
            print(f"发现已有结果 {len(completed_keys)} 个，将跳过这些实验")
        except:
            pass
    
    for fault_type in fault_types:
        for modality_version in modality_versions:
            current += 1
            key = f"{fault_type}_{modality_version}"
            
            if key in completed_keys and skip_failed:
                print(f"\n[{current}/{total}] 跳过已完成实验: {fault_type} / {modality_version}")
                continue
            
            print(f"\n{'='*100}")
            print(f"[{current}/{total}] 运行实验: {dataset_name} | {fault_type} | {modality_version}")
            
            try:
                metrics = run_single_experiment(dataset_name, fault_type, modality_version)
                all_metrics[key] = metrics
                
                # 实时保存结果
                save_results_incremental(dataset_name, all_metrics)
                
            except Exception as e:
                print(f"✗ 实验异常: {e}")
                metrics = ExperimentMetrics(dataset_name, fault_type, modality_version)
                metrics.status = 'failed'
                metrics.error_msg = str(e)
                all_metrics[key] = metrics
    
    return all_metrics


def save_results_incremental(dataset_name: str, all_metrics: Dict[str, ExperimentMetrics], output_dir: str = None):
    """增量保存结果"""
    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, 'results', f'{dataset_name}_by_fault')
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存详细结果
    csv_columns = get_csv_headers()
    rows = [m.to_dict() for m in all_metrics.values() if m.status == 'completed']
    
    if rows:
        df = pd.DataFrame(rows)
        df = df[csv_columns]  # 确保列顺序正确
        csv_file = os.path.join(output_dir, 'all_results.csv')
        df.to_csv(csv_file, index=False)
        print(f"✓ 已保存 {len(rows)} 条结果到 {csv_file}")


def generate_summary_tables(dataset_name: str, all_metrics: Dict[str, ExperimentMetrics], output_dir: str = None):
    """生成汇总表格"""
    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, 'results', f'{dataset_name}_by_fault')
    
    os.makedirs(output_dir, exist_ok=True)
    
    fault_types = DATASET_FAULT_TYPES.get(dataset_name, [])
    
    # 创建 HR@K 汇总表格
    summary_data = []
    for fault_type in fault_types:
        row = {'fault_type': fault_type}
        for modality_version in MODALITY_VERSIONS:
            modality_short = MODALITY_MAPPING[modality_version]
            key = f"{fault_type}_{modality_version}"
            
            if key in all_metrics and all_metrics[key].status == 'completed':
                m = all_metrics[key]
                row[f'{modality_short}_HR@1'] = m.top1
                row[f'{modality_short}_HR@3'] = m.top3
                row[f'{modality_short}_HR@5'] = m.top5
            else:
                row[f'{modality_short}_HR@1'] = np.nan
                row[f'{modality_short}_HR@3'] = np.nan
                row[f'{modality_short}_HR@5'] = np.nan
        summary_data.append(row)
    
    summary_df = pd.DataFrame(summary_data)
    summary_file = os.path.join(output_dir, 'summary_hr_metrics.csv')
    summary_df.to_csv(summary_file, index=False)
    print(f"✓ HR@K 汇总表已保存: {summary_file}")
    
    # 创建 MRR 汇总矩阵
    mrr_matrix = pd.DataFrame(index=fault_types, columns=[MODALITY_MAPPING[v] for v in MODALITY_VERSIONS])
    for fault_type in fault_types:
        for modality_version in MODALITY_VERSIONS:
            modality_short = MODALITY_MAPPING[modality_version]
            key = f"{fault_type}_{modality_version}"
            if key in all_metrics and all_metrics[key].status == 'completed':
                mrr_matrix.loc[fault_type, modality_short] = all_metrics[key].mrr
            else:
                mrr_matrix.loc[fault_type, modality_short] = np.nan
    
    mrr_file = os.path.join(output_dir, 'mrr_matrix.csv')
    mrr_matrix.to_csv(mrr_file)
    print(f"✓ MRR 矩阵已保存: {mrr_file}")
    
    return summary_df, mrr_matrix


# ============================================================================
# 主程序
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='按故障类型和模态运行完整实验')
    parser.add_argument('--dataset', type=str, required=True, 
                        choices=['new_GAIA', 'aiops', 'ob', 'tt'],
                        help='数据集名称')
    parser.add_argument('--fault-type', type=str, default=None, help='特定故障类型')
    parser.add_argument('--modality', type=str, default=None, help='特定模态版本')
    parser.add_argument('--output-dir', type=str, default=None, help='结果输出目录')
    parser.add_argument('--skip-failed', action='store_true', help='跳过已完成的实验')
    parser.add_argument('--resume-from', type=str, default=None, help='从已有的结果 CSV 恢复')
    
    args = parser.parse_args()
    
    # 确定要运行的实验
    fault_types = [args.fault_type] if args.fault_type else DATASET_FAULT_TYPES.get(args.dataset, [])
    modality_versions = [args.modality] if args.modality else MODALITY_VERSIONS
    output_dir = args.output_dir or os.path.join(PROJECT_ROOT, 'results', f'{args.dataset}_by_fault')
    
    print("="*150)
    print(f"按故障类型和模态进行完整实验运行 - 数据集: {args.dataset}")
    print("="*150)
    print(f"故障类型数: {len(fault_types)}")
    print(f"模态版本数: {len(modality_versions)}")
    print(f"总实验数: {len(fault_types) * len(modality_versions)}")
    print(f"输出目录: {output_dir}")
    
    # 运行所有实验
    all_metrics = run_all_experiments(
        dataset_name=args.dataset,
        fault_types=fault_types,
        modality_versions=modality_versions,
        skip_failed=args.skip_failed,
        resume_from=args.resume_from
    )
    
    # 统计
    completed = sum(1 for m in all_metrics.values() if m.status == 'completed')
    failed = sum(1 for m in all_metrics.values() if m.status == 'failed')
    
    print(f"\n\n实验统计: 成功 {completed}, 失败 {failed}")
    
    # 生成报告
    print("\n" + "="*150)
    print("生成报告...")
    print("="*150)
    
    try:
        generate_summary_tables(args.dataset, all_metrics, output_dir)
        save_results_incremental(args.dataset, all_metrics, output_dir)
    except Exception as e:
        print(f"✗ 生成报告失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n✓ 所有实验完成！")


if __name__ == "__main__":
    main()