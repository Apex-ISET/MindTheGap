"""
如何使用按故障类型和模态组合的数据集进行训练

本脚本展示了如何修改 main.py 来支持新的数据集结构和模态选择
"""

# ============================================================================
# 配置修改示例
# ============================================================================

# 原始配置 (main.py 中):
# DATASET_NAME = 'tt'
# MODALITY_COMBINATION = ['metric','log','trace']

# ============================================================================
# 修改方案 1: 按故障类型和模态进行分开训练
# ============================================================================

# 选择要训练的故障类型和模态
FAULT_TYPE = 'login_failure'          # 可选值: 'access permission denied exception', 
                                        #        'file moving program', 'login failure',
                                        #        'memory_anomalies', 'normal memory freed label'

MODALITY_VERSION = 'TML_all_modalities'  # 可选值: 'TML_all_modalities', 'TL_trace_log',
                                          #        'ML_metric_log', 'TM_trace_metric',
                                          #        'T_trace_only', 'M_metric_only', 'L_log_only'

# 自动构造数据集路径
DATASET_NAME = f'new_GAIA_by_fault/{FAULT_TYPE}/{MODALITY_VERSION}'

# 根据模态版本名称确定模态组合
MODALITY_MAPPING = {
    'TML_all_modalities': ['metric', 'log', 'trace'],
    'TL_trace_log': ['trace', 'log'],
    'ML_metric_log': ['metric', 'log'],
    'TM_trace_metric': ['trace', 'metric'],
    'T_trace_only': ['trace'],
    'M_metric_only': ['metric'],
    'L_log_only': ['log']
}

MODALITY_COMBINATION = MODALITY_MAPPING[MODALITY_VERSION]

# ============================================================================
# 修改方案 2: 使用循环进行所有组合的批量训练
# ============================================================================

# 如果想要进行完整的组合实验 (5 × 7 = 35 次训练):

fault_types = [
    'access permission denied exception',
    'file moving program',
    'login failure',
    'memory_anomalies',
    'normal memory freed label'
]

modality_versions = [
    'TML_all_modalities',
    'TL_trace_log',
    'ML_metric_log',
    'TM_trace_metric',
    'T_trace_only',
    'M_metric_only',
    'L_log_only'
]

modality_mapping = {
    'TML_all_modalities': ['metric', 'log', 'trace'],
    'TL_trace_log': ['trace', 'log'],
    'ML_metric_log': ['metric', 'log'],
    'TM_trace_metric': ['trace', 'metric'],
    'T_trace_only': ['trace'],
    'M_metric_only': ['metric'],
    'L_log_only': ['log']
}

# 批量训练循环
for fault_type in fault_types:
    for modality_version in modality_versions:
        # 设置当前的数据集和模态
        DATASET_NAME = f'new_GAIA_by_fault/{fault_type}/{modality_version}'
        MODALITY_COMBINATION = modality_mapping[modality_version]
        
        print(f"\n训练: {fault_type} + {modality_version}")
        print(f"  数据集路径: {DATASET_NAME}")
        print(f"  模态组合: {MODALITY_COMBINATION}")
        
        # 这里调用实际的训练代码
        # train(DATASET_NAME, MODALITY_COMBINATION, ...)

# ============================================================================
# 在 main.py 中的实际修改步骤
# ============================================================================

"""
1. 在 main.py 的配置区域（第 10-20 行左右），修改以下内容:

   # 之前:
   DATASET_NAME = 'tt'
   MODALITY_COMBINATION = ['metric','log','trace']
   
   # 修改为:
   FAULT_TYPE = 'login_failure'
   MODALITY_VERSION = 'TML_all_modalities'
   DATASET_NAME = f'new_GAIA_by_fault/{FAULT_TYPE}/{MODALITY_VERSION}'
   
   # 模态映射表
   MODALITY_MAPPING = {
       'TML_all_modalities': ['metric', 'log', 'trace'],
       'TL_trace_log': ['trace', 'log'],
       'ML_metric_log': ['metric', 'log'],
       'TM_trace_metric': ['trace', 'metric'],
       'T_trace_only': ['trace'],
       'M_metric_only': ['metric'],
       'L_log_only': ['log']
   }
   MODALITY_COMBINATION = MODALITY_MAPPING[MODALITY_VERSION]

2. 数据集加载的部分应该自动适应新的结构，因为:
   - 维度信息从 feature_dimensions.json 读取
   - 样本数据从 samples.pkl 读取
   - 这两个文件都已经在新的数据集结构中正确生成

3. 如果想要为每个故障类型创建单独的配置文件:
   - 创建 config/login_failure.yaml
   - 创建 config/memory_anomalies.yaml
   - 等等

4. 在 RESULTS_DIR 中为不同的故障类型创建不同的子目录:
   - RESULTS_DIR = f'result_new_gaia_by_fault/{FAULT_TYPE}'
   - 这样可以将不同故障类型的结果分别保存

5. 如果想要自动化训练所有 35 个组合，可以创建一个包装脚本:
   - 参考本文件中的 "修改方案 2" 部分
"""

# ============================================================================
# 新增的辅助函数 (可添加到 main.py)
# ============================================================================

def get_modality_combination(modality_version: str):
    """根据模态版本名称获取模态组合列表"""
    mapping = {
        'TML_all_modalities': ['metric', 'log', 'trace'],
        'TL_trace_log': ['trace', 'log'],
        'ML_metric_log': ['metric', 'log'],
        'TM_trace_metric': ['trace', 'metric'],
        'T_trace_only': ['trace'],
        'M_metric_only': ['metric'],
        'L_log_only': ['log']
    }
    return mapping.get(modality_version, ['metric', 'log', 'trace'])

def is_valid_fault_type(fault_type: str) -> bool:
    """检查故障类型是否有效"""
    valid_types = [
        'access permission denied exception',
        'file moving program',
        'login failure',
        'memory_anomalies',
        'normal memory freed label'
    ]
    return fault_type in valid_types

def validate_dataset_path(dataset_path: str, base_dir: str = 'data') -> bool:
    """验证数据集路径是否存在"""
    import os
    full_path = os.path.join(base_dir, dataset_path)
    required_files = [
        'cases.csv',
        'feature_dimensions.json',
        'samples/samples.pkl',
        'edges.json',
        'graphs_info/node_hash.pkl'
    ]
    
    for file in required_files:
        if not os.path.exists(os.path.join(full_path, file)):
            print(f"缺少文件: {file}")
            return False
    
    return True
