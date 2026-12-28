import yaml
import os
import pickle
import json
import pandas as pd
import numpy as np # 引入 numpy 用于特征处理

from utils.public_functions import load_samples
from models.train import train
from models.evaluation import get_eval_df
import warnings
warnings.filterwarnings('ignore')

# 项目根目录（DeepHunt/），用于统一解析配置和相对路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ==============================================================================
# 1. 配置区域 (Configuration Area)
# ==============================================================================
DATASET_NAME = 'tt'  # <-- 指定要运行的数据集名称

# --- [核心修改 1]: 模态组合选择 ---
# 在这里指定你想要运行的模态组合。
# 单模态示例: ['metric'], ['log'], ['trace']
# 双模态示例: ['metric', 'log'], ['metric', 'trace'], ['log', 'trace']
# 全模态 (原始行为): ['metric', 'log', 'trace']
MODALITY_COMBINATION = ['metric','log','trace'] # <-- 在这里修改你想要的组合

# --- 全局目录定义 (保持不变) ---
CONFIG_DIR = os.path.join(PROJECT_ROOT, 'config')
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results')
BASE_DATA_DIR = os.path.join(PROJECT_ROOT, 'data')


# ==============================================================================
# 2. 自动加载与校准配置 (Auto-loading and Calibration)
# ==============================================================================
print(f"========== 准备运行数据集: {DATASET_NAME} ==========")
# 生成一个唯一的组合名称，用于文件名，例如 "metric_log"
combination_name = '_'.join(sorted(MODALITY_COMBINATION))
print(f"当前选择的模态组合: {MODALITY_COMBINATION} (标识: {combination_name})")


# --- 加载基础配置文件 (保持不变) ---
config_file = os.path.join(CONFIG_DIR, f"{DATASET_NAME}.yaml")
try:
    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    print(f"成功加载基础配置: {config_file}")
    # 将配置中的相对数据路径解析为相对项目根目录的绝对路径
    for _key in ('case_dir', 'graph_dir', 'sample_dir'):
        _p = config.get('path', {}).get(_key)
        if _p and not os.path.isabs(_p):
            config['path'][_key] = os.path.join(PROJECT_ROOT, _p)
except FileNotFoundError:
    print(f"错误: 配置文件 '{config_file}' 不存在。")
    exit()

# --- 从文件加载所有可能的维度信息 (保持不变) ---
dataset_folder_name = f"{DATASET_NAME}_dataset"
dims_path = os.path.join(BASE_DATA_DIR, dataset_folder_name, 'feature_dimensions.json')
try:
    with open(dims_path, 'r') as f:
        dims_info = json.load(f)
    print(f"成功加载维度信息文件: {dims_path}")
    
    # 存储所有模态的原始维度
    all_dims = {
        'metric': dims_info.get('metric_dim', 0),
        'log': dims_info.get('log_dim', 0),
        'trace': dims_info.get('trace_dim', 0)
    }
    print(f"原始全模态维度 -> Metric: {all_dims['metric']}, Log: {all_dims['log']}, Trace: {all_dims['trace']}")

except FileNotFoundError:
    print(f"警告: 未找到维度文件 '{dims_path}'。无法继续进行模态选择。")
    exit()


# --- [核心修改 2]: 根据选择的模态动态计算维度和特征跨度 ---
print("\n正在根据选择的模态进行动态维度校准...")
selected_in_dim = 0
selected_feat_span = []
# 定义模态的固定顺序，以确保特征拼接的顺序始终一致
MODALITY_ORDER = ['metric', 'log', 'trace'] 

# 用于构建特征筛选掩码的切片列表
feature_slices = []
current_offset = 0
total_offset = 0

for modality in MODALITY_ORDER:
    dim = all_dims[modality]
    if dim > 0:
        if modality in MODALITY_COMBINATION:
            # 如果此模态被选中，则累加其维度，并记录其特征跨度
            span_start = selected_in_dim
            span_end = selected_in_dim + dim - 1
            selected_feat_span.append([span_start, span_end])
            selected_in_dim += dim
            
            # 记录需要从原始数据中提取的切片范围
            feature_slices.append(slice(total_offset, total_offset + dim))
        total_offset += dim # 无论是否选中，总偏移量都需要增加

# 使用动态计算出的维度信息，覆盖掉配置中的值
config['model_param']['in_dim'] = selected_in_dim
config['model_param']['feat_span'] = selected_feat_span
config['feat_dim'] = {m: all_dims[m] for m in MODALITY_COMBINATION} # 更新配置以反映当前模态

print("动态维度校准完成。")
print(f"当前生效模态: {list(config['feat_dim'].keys())}")
print(f"模型输入维度 (in_dim): {selected_in_dim}")
print(f"特征跨度 (feat_span): {selected_feat_span}")


# ==============================================================================
# 3. 执行流程 (Execution Flow)
# ==============================================================================
# --- [核心修改 3]: 创建包含模态组合名称的结果目录 ---
res_dir = os.path.join(RESULTS_DIR, DATASET_NAME, combination_name)
os.makedirs(res_dir, exist_ok=True)
print(f"\n结果将保存至: {res_dir}")

# --- 加载原始样本数据 (保持不变) ---
print("正在加载原始样本数据...")
train_samples_raw, test_samples_raw = load_samples(config['path']['sample_dir'])
print(f"原始数据加载完成. 样本数: {len(train_samples_raw)}")

# main.py

# main.py

def filter_features_by_modality(samples):
    """
    根据全局计算的 feature_slices，从样本中提取所需的特征列。
    这个函数现在知道真实的样本结构是 [timestamp, graph, feature_tensor]。
    """
    if not samples:
        return []
    
    filtered_samples = []
    for i, sample in enumerate(samples):
        # --- [核心修改 1]: 从 sample[2] 获取特征 ---
        # 检查样本结构是否基本正确 (至少有3个元素，且第3个是 tensor)
        if len(sample) < 3 or not hasattr(sample[2], 'numpy'):
            print(f"警告: 样本 {i} 格式不符合预期 [timestamp, graph, tensor]，将被跳过。样本内容: {sample}")
            continue

        # 将 PyTorch tensor 转换为 Numpy array 以便进行切片
        original_features_tensor = sample[2]
        original_features = original_features_tensor.numpy()

        # --- [核心修改 2]: original_features 现在是正确的特征矩阵 ---
        # 检查特征维度是否与 feature_dimensions.json 中的总维度匹配
        total_dim_from_file = all_dims['metric'] + all_dims['log'] + all_dims['trace']
        if original_features.shape[1] != total_dim_from_file:
             print(f"警告: 样本 {i} 的特征维度 ({original_features.shape[1]}) 与 feature_dimensions.json 中定义的总维度 ({total_dim_from_file}) 不匹配。请检查数据预处理步骤。该样本将被跳过。")
             continue

        # 使用 np.r_ 将多个切片拼接成新的特征向量
        # 注意: 这里的 original_features 是一个 (num_nodes, total_dim) 的二维矩阵
        # 我们需要对每一行（每个节点）都进行切片
        selected_features_per_node = [np.r_[tuple(node_features[s] for s in feature_slices)] for node_features in original_features]
        
        # 将处理后的节点特征列表重新组合成一个新的 Numpy 数组
        selected_features = np.array(selected_features_per_node)
        
        # --- [核心修改 3]: 将 Numpy 数组转回 PyTorch Tensor ---
        # 因为后续的模型训练代码可能期望输入是 Tensor
        # 如果模型内部会处理 Numpy，这一步可以省略
        import torch
        selected_features_tensor = torch.from_numpy(selected_features).float()

        # 创建一个新的样本列表，只替换特征张量部分
        new_sample = [sample[0], sample[1], selected_features_tensor]
        filtered_samples.append(new_sample)
        
    return filtered_samples

print(f"正在筛选特征以匹配模态组合: {MODALITY_COMBINATION}...")
train_samples = filter_features_by_modality(train_samples_raw)
test_samples = filter_features_by_modality(test_samples_raw)
print("特征筛选完成。")


# --- 确定训练样本数量 (保持不变) ---
num_samples_str = str(config['train_samples_num'])
input_samples = train_samples if num_samples_str.lower() == 'whole' else train_samples[:int(num_samples_str)]


# --- 训练无监督模型 (保持不变, 因为已传入正确的维度) ---
print("\n开始模型训练...")
model = train(input_samples, config['model_param'])
print("模型训练完成。")

# --- 保存模型 (路径更新) ---
naive_model_path = os.path.join(res_dir, 'naive_model.pkl')
with open(naive_model_path, 'wb') as f:
    pickle.dump(model, f)
print(f"模型已保存至: {naive_model_path}")

# --- 评估与根因定位 (保持不变, 因为已传入正确的配置) ---
print("\n开始评估与根因定位...")
cases = pd.read_csv(config['path']['case_dir'])
test_df, res_dict = get_eval_df(model, cases, test_samples, config)
print("评估流程完成。")

# --- 保存结果 (路径更新) ---
test_df_path = os.path.join(res_dir, 'test_df.csv')
res_path = os.path.join(res_dir, 'res.json')
test_df.to_csv(test_df_path, index=False)
with open(res_path, 'w', encoding='utf-8') as f:
    json.dump(res_dict, f, indent=4, ensure_ascii=False)

print("\n结果保存完毕。")
print(f"详细排名已保存至: {test_df_path}")
print(f"评估分数已保存至: {res_path}")

print(f"\n数据集 {DATASET_NAME} 在模态组合 {combination_name} 上的运行结束。")
print("最终评估分数:")
print(json.dumps(res_dict, indent=4))

































# import yaml
# import os
# import pickle
# import json
# import pandas as pd

# from utils.public_functions import load_samples
# from models.train import train
# from models.evaluation import get_eval_df
# import warnings
# warnings.filterwarnings('ignore')

# # 1. 配置区域: 指定数据集
# DATASET_NAME = 'tt'  # <-- 指定要运行的数据集名称

# # 全局目录定义
# CONFIG_DIR = 'config'
# RESULTS_DIR = 'result_tt'
# BASE_DATA_DIR = 'data'


# # 2. 自动加载与校准配置
# print(f"========== 准备运行数据集: {DATASET_NAME} ==========")

# # 加载基础配置文件
# config_file = os.path.join(CONFIG_DIR, f"{DATASET_NAME}.yaml")
# try:
#     with open(config_file, 'r', encoding='utf-8') as f:
#         config = yaml.load(f, Loader=yaml.FullLoader)
#     print(f"成功加载基础配置: {config_file}")
# except FileNotFoundError:
#     print(f"错误: 配置文件 '{config_file}' 不存在。")
#     exit()

# # --- 自动维度校准 ---
# # 从数据预处理的输出中读取真实的维度信息
# dims_path = os.path.join(BASE_DATA_DIR, DATASET_NAME, 'feature_dimensions.json')
# try:
#     with open(dims_path, 'r') as f:
#         dims_info = json.load(f)
#     print(f"成功加载维度信息文件: {dims_path}")

#     # 从json获取正确的维度
#     metric_dim = dims_info['metric_dim']
#     log_dim = dims_info['log_dim']
#     trace_dim = dims_info['trace_dim']
#     total_dim = dims_info['total_dim']

#     # 自动计算特征跨度 (feat_span)，顺序: Metric -> Log -> Trace
#     feat_span = []
#     if metric_dim > 0: feat_span.append([0, metric_dim - 1])
#     if log_dim > 0: feat_span.append([metric_dim, metric_dim + log_dim - 1])
#     if trace_dim > 0: feat_span.append([metric_dim + log_dim, total_dim - 1])

#     # 使用正确的维度信息，覆盖掉从YAML加载的可能已过时的值
#     config['feat_dim']['metric'] = metric_dim
#     config['model_param']['in_dim'] = total_dim
#     config['model_param']['feat_span'] = feat_span
#     print("模型维度参数已根据 feature_dimensions.json 自动校准。")
#     print(f"当前生效维度 -> Metric: {metric_dim}, Log: {log_dim}, Trace: {trace_dim}, Total: {total_dim}")

# except FileNotFoundError:
#     print(f"警告: 未找到维度文件 '{dims_path}'。将使用YAML中定义的维度。")
#     print("强烈建议先运行 csv_2_pkl.py 生成维度文件以避免错误。")


# # 3. 执行流程
# # 创建结果目录
# res_dir = os.path.join(RESULTS_DIR, DATASET_NAME)
# os.makedirs(res_dir, exist_ok=True)
# print(f"结果将保存至: {res_dir}")

# # 加载样本数据
# print("\n正在加载样本数据...")
# train_samples, test_samples = load_samples(config['path']['sample_dir'])
# print(f"数据加载完成. 样本数: {len(train_samples)}")

# # 确定训练样本数量
# num_samples_str = str(config['train_samples_num'])
# input_samples = train_samples if num_samples_str.lower() == 'whole' else train_samples[:int(num_samples_str)]


# # 训练无监督模型
# print("\n开始模型训练...")
# model = train(input_samples, config['model_param'])
# print("模型训练完成。")

# # 保存模型
# naive_model_path = os.path.join(res_dir, 'naive_model.pkl')
# with open(naive_model_path, 'wb') as f:
#     pickle.dump(model, f)
# print(f"模型已保存至: {naive_model_path}")

# # 评估与根因定位
# print("\n开始评估与根因定位...")
# cases = pd.read_csv(config['path']['case_dir'])
# test_df, res_dict = get_eval_df(model, cases, test_samples, config)
# print("评估流程完成。")

# # 保存结果
# test_df_path = os.path.join(res_dir, 'test_df.csv')
# res_path = os.path.join(res_dir, 'res.json')
# test_df.to_csv(test_df_path, index=False)
# with open(res_path, 'w', encoding='utf-8') as f:
#     json.dump(res_dict, f, indent=4, ensure_ascii=False)

# print("\n结果保存完毕。")
# print(f"详细排名已保存至: {test_df_path}")
# print(f"评估分数已保存至: {res_path}")

# print(f"\n数据集 {DATASET_NAME} 运行结束。")
# print("最终评估分数:")
# print(json.dumps(res_dict, indent=4))