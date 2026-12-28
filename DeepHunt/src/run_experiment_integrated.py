"""
集成实验运行脚本: 为每个故障类型和模态组合运行完整的训练和评估

这个脚本集成了 main.py 中的训练流程，用于在不同故障类型和模态组合下运行实验，
并收集详细的性能指标。

使用方法:
    python run_experiment_integrated.py [--fault-type TYPE] [--modality VERSION] [--skip-failed]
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

# ============================================================================
# 配置和常量
# ============================================================================

DATA_NAME = 'new_GAIA'
# DATA_NAME = 'aiops'
# DATA_NAME = 'ob'
# DATA_NAME = 'tt'
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(PROJECT_ROOT, 'src')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
CONFIG_DIR = os.path.join(PROJECT_ROOT, 'config')
RESULTS_BASE_DIR = os.path.join(PROJECT_ROOT, 'results', DATA_NAME + '_by_fault')
# 导入项目模块
sys.path.insert(0, SRC_DIR)
from utils.public_functions import load_samples, load_init
from models.train import train
from models.evaluation import get_eval_df, evaluation, calculate_mrr

FAULT_TYPES = [
    'access permission denied exception',
    'file moving program',
    'login failure',
    'memory_anomalies',
    'normal memory freed label'
]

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

# ============================================================================
# 实验指标收集类
# ============================================================================

class ExperimentMetrics:
    """收集和管理单个实验的指标"""
    
    def __init__(self, fault_type: str, modality_version: str):
        self.fault_type = fault_type
        self.modality_version = modality_version
        self.modality_short = MODALITY_MAPPING[modality_version]
        
        # 基本信息
        self.owner = 'deephunt'
        self.method_id = 'DeepHunt'
        self.dataset_id = DATA_NAME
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
        self.status = 'pending'  # pending, running, completed, failed
        self.error_msg = None
    
    def to_dict(self) -> dict:
        """转换为字典格式"""
        return {
            'owner': self.owner,
            'method_id': self.method_id,
            'dataset_id': self.dataset_id,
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
    
    def to_csv_row(self) -> list:
        """转换为 CSV 行"""
        d = self.to_dict()
        return [d[key] for key in [
            'owner', 'method_id', 'dataset_id', 'modality', 'seed', 'size_gb',
            'n_records', 't_preprocess_sec', 't_train_sec', 't_infer_p50_ms',
            't_infer_p95_ms', 'peak_rss_gb', 'cpu_time_sec', 'mrr', 'top1',
            'top3', 'top5', 'metrics_active_series', 'logs_template_count',
            'traces_avg_spans_per_trace'
        ]]

def get_csv_headers() -> list:
    """获取 CSV 的列头"""
    return [
        'owner', 'method_id', 'dataset_id', 'modality', 'seed', 'size_gb',
        'n_records', 't_preprocess_sec', 't_train_sec', 't_infer_p50_ms',
        't_infer_p95_ms', 'peak_rss_gb', 'cpu_time_sec', 'mrr', 'top1',
        'top3', 'top5', 'metrics_active_series', 'logs_template_count',
        'traces_avg_spans_per_trace'
    ]

# ============================================================================
# 数据加载和准备函数
# ============================================================================

def load_dataset_for_fault_modality(fault_type: str, modality_version: str) -> Tuple[pd.DataFrame, List, Dict, Dict]:
    """加载特定故障类型和模态的数据集"""
    dataset_path = os.path.join(DATA_DIR, f'{DATA_NAME}_by_fault_drop/{fault_type}/{modality_version}')
    
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"数据集不存在: {dataset_path}")
    
    # 加载 cases.csv
    cases_file = os.path.join(dataset_path, 'cases.csv')
    cases = pd.read_csv(cases_file)
    
    # 加载 samples.pkl
    samples_file = os.path.join(dataset_path, 'samples/samples.pkl')
    samples = torch.load(samples_file)
    
    # 加载特征维度
    dims_file = os.path.join(dataset_path, 'feature_dimensions.json')
    with open(dims_file, 'r') as f:
        dims = json.load(f)
    
    # 加载 edges.json
    edges_file = os.path.join(dataset_path, 'edges.json')
    with open(edges_file, 'r') as f:
        edges = json.load(f)
    
    return cases, samples, dims, edges

def get_dataset_info(fault_type: str, modality_version: str) -> Dict:
    """获取数据集统计信息"""
    dataset_path = os.path.join(DATA_DIR, f'{DATA_NAME}_by_fault_drop/{fault_type}/{modality_version}')
    
    # 文件大小
    total_size = 0
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            file_path = os.path.join(root, file)
            total_size += os.path.getsize(file_path)
    
    size_gb = total_size / (1024**3)
    
    # 记录数
    cases_file = os.path.join(dataset_path, 'cases.csv')
    n_records = 0
    if os.path.exists(cases_file):
        cases = pd.read_csv(cases_file)
        n_records = len(cases)
    
    return {
        'size_gb': size_gb,
        'n_records': n_records
    }

def load_config_for_modality(fault_type: str, modality_version: str) -> Dict:
    """加载配置文件"""
    # 使用 DATA_NAME 的配置作为基础
    config_file = os.path.join(CONFIG_DIR, f'{DATA_NAME}.yaml')
    
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"配置文件不存在: {config_file}")
    
    with open(config_file, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    
    # 修改数据集路径以指向新的 by_fault 数据集
    dataset_path = f'{DATA_NAME}_by_fault_drop/{fault_type}/{modality_version}'
    config['path']['sample_dir'] = os.path.join(DATA_DIR, dataset_path, 'samples')
    config['path']['case_dir'] = os.path.join(DATA_DIR, dataset_path, 'cases.csv')
    config['path']['graph_dir'] = os.path.join(DATA_DIR, dataset_path, 'graphs_info')
    
    # 加载特征维度并设置模型参数
    dims_file = os.path.join(DATA_DIR, dataset_path, 'feature_dimensions.json')
    with open(dims_file, 'r') as f:
        dims = json.load(f)
    
    # 根据模态组合设置特征维度
    modality_combo = MODALITY_COMBO_MAPPING[modality_version]
    
    # 计算特征跨度
    # 重要：必须按 metric -> trace -> log 的顺序（与原始配置一致）
    feat_span = []
    in_dim = 0
    
    for modality in ['metric', 'trace', 'log']:
        dim = dims.get(f'{modality}_dim', 0)
        if modality in modality_combo and dim > 0:
            feat_span.append([in_dim, in_dim + dim - 1])
            in_dim += dim
    
    config['model_param']['in_dim'] = in_dim
    config['model_param']['feat_span'] = feat_span
    
    # 调试信息
    if False:  # 设为 True 以启用调试输出
        print(f"[DEBUG] {modality_version}: in_dim={in_dim}, feat_span={feat_span}")
    
    return config

# ============================================================================
# 实验运行函数
# ============================================================================

def run_single_experiment(fault_type: str, modality_version: str, verbose: bool = True) -> ExperimentMetrics:
    """运行单个实验"""
    
    metrics = ExperimentMetrics(fault_type, modality_version)
    metrics.status = 'running'
    
    try:
        print(f"\n{'='*100}")
        print(f"实验: [{fault_type}] + [{modality_version}]")
        print(f"{'='*100}")
        
        # 1. 收集数据集信息
        print(f"\n[1/5] 收集数据集信息...")
        dataset_info = get_dataset_info(fault_type, modality_version)
        metrics.size_gb = dataset_info['size_gb']
        metrics.n_records = dataset_info['n_records']
        print(f"✓ 数据集大小: {metrics.size_gb:.6f} GB, 记录数: {metrics.n_records}")
        
        # 2. 加载数据集
        print(f"\n[2/5] 加载数据集...")
        preprocess_start = time.time()
        cases, samples, dims, edges = load_dataset_for_fault_modality(fault_type, modality_version)
        metrics.t_preprocess_sec = time.time() - preprocess_start
        
        print(f"✓ 加载完成: {len(cases)} 条案例, {len(samples)} 条样本, 特征维度 {dims.get('total_dim', 0)}")
        print(f"  预处理耗时: {metrics.t_preprocess_sec:.6f} 秒")
        
        # 3. 加载配置
        print(f"\n[3/5] 加载配置...")
        config = load_config_for_modality(fault_type, modality_version)
        in_dim = config['model_param']['in_dim']
        print(f"✓ 配置加载完成，模型输入维度: {in_dim}")
        
        # 4. 训练模型
        print(f"\n[4/5] 训练模型...")
        train_start = time.time()
        process = psutil.Process(os.getpid())
        
        # 分割训练/测试集
        n_samples = len(samples)
        n_train = int(n_samples * 0.7)  # 70% 训练
        train_samples = samples[:n_train]
        test_samples = samples[n_train:]
        
        print(f"  训练样本: {len(train_samples)}, 测试样本: {len(test_samples)}")
        
        # 训练
        model = train(train_samples, config['model_param'])
        metrics.t_train_sec = time.time() - train_start
        metrics.peak_rss_gb = process.memory_info().rss / (1024**3)
        
        print(f"✓ 训练完成，耗时: {metrics.t_train_sec:.6f} 秒")
        print(f"  峰值内存: {metrics.peak_rss_gb:.6f} GB")
        
        # 5. 评估模型
        print(f"\n[5/5] 评估模型...")
        
        # 获取评估结果
        test_df, res_dict, infer_times_ms = get_eval_df(model, cases, test_samples, config)
        
        # 提取指标
        res_all = evaluation(test_df, 5)  # top-1, top-3, top-5, top-10 等
        mrr = calculate_mrr(test_df)
        
        metrics.mrr = float(mrr)
        metrics.top1 = float(res_all[0])
        metrics.top3 = float(res_all[2]) if len(res_all) > 2 else float(res_all[-1])
        metrics.top5 = float(res_all[4]) if len(res_all) > 4 else float(res_all[-1])
        
        # 推理时间统计
        if infer_times_ms:
            infer_times_ms = np.array(infer_times_ms)
            metrics.t_infer_p50_ms = float(np.percentile(infer_times_ms, 50))
            metrics.t_infer_p95_ms = float(np.percentile(infer_times_ms, 95))
        
        print(f"✓ 评估完成")
        print(f"  MRR: {metrics.mrr:.6f}")
        print(f"  HR@1: {metrics.top1:.6f}, HR@3: {metrics.top3:.6f}, HR@5: {metrics.top5:.6f}")
        print(f"  推理时间 P50: {metrics.t_infer_p50_ms:.6f} ms, P95: {metrics.t_infer_p95_ms:.6f} ms")
        
        # 6. 数据特征信息
        metrics.metrics_active_series = dims.get('metric_dim', 0)
        metrics.logs_template_count = dims.get('log_dim', 0)
        metrics.traces_avg_spans_per_trace = float(dims.get('trace_dim', 0))
        
        metrics.status = 'completed'
        return metrics
        
    except Exception as e:
        print(f"✗ 实验失败: {e}")
        metrics.status = 'failed'
        metrics.error_msg = str(e)
        return metrics

# ============================================================================
# 批量运行和报告生成
# ============================================================================

def run_all_experiments(fault_types: List[str] = None, modality_versions: List[str] = None) -> Dict[str, ExperimentMetrics]:
    """批量运行所有实验"""
    
    if fault_types is None:
        fault_types = FAULT_TYPES
    if modality_versions is None:
        modality_versions = MODALITY_VERSIONS
    
    all_metrics = {}
    total = len(fault_types) * len(modality_versions)
    current = 0
    
    for fault_type in fault_types:
        for modality_version in modality_versions:
            current += 1
            print(f"\n{'='*100}")
            print(f"[{current}/{total}] 运行实验")
            
            try:
                metrics = run_single_experiment(fault_type, modality_version)
                key = f"{fault_type}_{modality_version}"
                all_metrics[key] = metrics
            except Exception as e:
                print(f"✗ 实验异常: {e}")
                metrics = ExperimentMetrics(fault_type, modality_version)
                metrics.status = 'failed'
                metrics.error_msg = str(e)
                key = f"{fault_type}_{modality_version}"
                all_metrics[key] = metrics
    
    return all_metrics

def generate_summary_table(all_metrics: Dict[str, ExperimentMetrics], output_dir: str = None) -> pd.DataFrame:
    """生成 HR@K 指标汇总表格 (5 × 7 × 3)"""
    
    if output_dir is None:
        output_dir = RESULTS_BASE_DIR
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建汇总数据
    summary_data = []
    
    for fault_type in FAULT_TYPES:
        row_data = {'fault_type': fault_type}
        
        for modality_version in MODALITY_VERSIONS:
            modality_short = MODALITY_MAPPING[modality_version]
            key = f"{fault_type}_{modality_version}"
            
            if key in all_metrics and all_metrics[key].status == 'completed':
                metrics = all_metrics[key]
                row_data[f'{modality_short}_HR@1'] = metrics.top1
                row_data[f'{modality_short}_HR@3'] = metrics.top3
                row_data[f'{modality_short}_HR@5'] = metrics.top5
            else:
                row_data[f'{modality_short}_HR@1'] = np.nan
                row_data[f'{modality_short}_HR@3'] = np.nan
                row_data[f'{modality_short}_HR@5'] = np.nan
        
        summary_data.append(row_data)
    
    summary_df = pd.DataFrame(summary_data)
    
    # 保存汇总表格
    summary_file = os.path.join(output_dir, 'summary_hr_metrics.csv')
    summary_df.to_csv(summary_file, index=False)
    print(f"\n✓ HR@K 汇总表格已保存: {summary_file}")
    
    return summary_df

def generate_detailed_reports(all_metrics: Dict[str, ExperimentMetrics], output_dir: str = None):
    """为每个故障类型生成详细的 CSV 报告"""
    
    if output_dir is None:
        output_dir = RESULTS_BASE_DIR
    os.makedirs(output_dir, exist_ok=True)
    
    csv_columns = get_csv_headers()
    
    # 为每个故障类型生成报告
    for fault_type in FAULT_TYPES:
        fault_type_dir = os.path.join(output_dir, fault_type.replace(' ', '_'))
        os.makedirs(fault_type_dir, exist_ok=True)
        
        # 收集该故障类型的所有实验结果
        fault_type_data = []
        
        for modality_version in MODALITY_VERSIONS:
            key = f"{fault_type}_{modality_version}"
            
            if key in all_metrics:
                metrics = all_metrics[key]
            else:
                metrics = ExperimentMetrics(fault_type, modality_version)
            
            fault_type_data.append(metrics.to_csv_row())
        
        # 创建 DataFrame
        fault_type_df = pd.DataFrame(fault_type_data, columns=csv_columns)
        
        # 保存 CSV
        csv_file = os.path.join(fault_type_dir, 'experiments.csv')
        fault_type_df.to_csv(csv_file, index=False)
        print(f"✓ {fault_type} 的详细报告已保存: {csv_file}")

def print_summary_table(summary_df: pd.DataFrame):
    """打印汇总表格"""
    print("\n" + "="*150)
    print("HR@K 指标汇总表格 (5 故障类型 × 7 模态 × 3 指标)")
    print("="*150)
    
    # 只显示关键列
    display_df = summary_df.copy()
    print(display_df.to_string(index=False))

# ============================================================================
# 主程序
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='按故障类型和模态运行完整实验')
    parser.add_argument('--fault-type', type=str, help='特定故障类型')
    parser.add_argument('--modality', type=str, help='特定模态版本')
    parser.add_argument('--output-dir', type=str, help='结果输出目录')
    parser.add_argument('--skip-failed', action='store_true', help='跳过失败的实验继续运行')
    
    args = parser.parse_args()
    
    # 确定要运行的实验
    fault_types = [args.fault_type] if args.fault_type else FAULT_TYPES
    modality_versions = [args.modality] if args.modality else MODALITY_VERSIONS
    output_dir = args.output_dir or RESULTS_BASE_DIR
    
    print("="*150)
    print("按故障类型和模态进行完整实验运行")
    print("="*150)
    print(f"故障类型数: {len(fault_types)}")
    print(f"模态版本数: {len(modality_versions)}")
    print(f"总实验数: {len(fault_types) * len(modality_versions)}")
    print(f"输出目录: {output_dir}")
    
    # 运行所有实验
    all_metrics = run_all_experiments(fault_types, modality_versions)
    
    # 统计
    completed = sum(1 for m in all_metrics.values() if m.status == 'completed')
    failed = sum(1 for m in all_metrics.values() if m.status == 'failed')
    
    print(f"\n\n实验统计: 成功 {completed}, 失败 {failed}")
    
    # 生成报告
    print("\n" + "="*150)
    print("生成报告...")
    print("="*150)
    
    try:
        summary_df = generate_summary_table(all_metrics, output_dir)
        generate_detailed_reports(all_metrics, output_dir)
        print_summary_table(summary_df)
    except Exception as e:
        print(f"✗ 生成报告失败: {e}")
    
    print("\n✓ 所有实验完成！")

if __name__ == "__main__":
    main()
