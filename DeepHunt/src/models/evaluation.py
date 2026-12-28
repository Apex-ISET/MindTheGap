import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from utils.public_functions import load_init
from models.layers import ModalLoss
from models.rc_scorer import naive_scorer, feedback, get_feedback_samples
import time

# test: output the loss for each node
def test(model, samples, node_hash, feat_span):

    test_start = time.time()
    count = 0
    mse = nn.MSELoss()
    infer_times_ms = []

    # --- 新增: 1. 获取模型所在的设备 ---
    # 这是一个健壮的写法，可以自动判断模型是在CPU还是GPU上
    device = next(model.parameters()).device
    print(f"评估将在设备 {device} 上运行。")

    with torch.no_grad():
        res = {}
        for ts, g, feats in samples:
            count += 1

            # --- 新增: 2. 将评估数据移动到与模型相同的设备上 ---
            g = g.to(device)
            feats = feats.to(device)

            sample_start = time.perf_counter()
            outputs = model.transform(g, feats)
            sample_end = time.perf_counter()
            infer_times_ms.append((sample_end - sample_start) * 1000)
            
            # 遍历当前图中的每个节点来计算损失
            for local_idx in range(outputs.shape[0]):
                global_name = None
                # 这个查找可以优化，但我们暂时保持原样
                for k, v in node_hash.items():
                    if v == local_idx:
                        global_name = k
                        break
                if global_name is None:
                    global_name = f"node_{local_idx}"
                
                # .cpu() 将结果从GPU传回CPU，以便进行后续的Python原生操作
                loss = mse(outputs[local_idx], feats[local_idx]).cpu()
                if global_name not in res:
                    res[global_name] = []
                res[global_name].append((ts, loss.item()))

    loss_df = pd.concat([pd.DataFrame(res[node], columns=['timestamp', node]).set_index('timestamp') for node in res], axis=1).reset_index()
    test_time = time.time() - test_start
    avg_test_time = test_time / count if count > 0 else 0
    print(f'测试在 {test_time:.4f} 秒内完成')
    print(f'平均每个样本测试耗时: {avg_test_time:.4f} 秒')
    return loss_df, infer_times_ms

def fd_test(test_cases, fd_model, samples, node_hash, window_size):
    fd_test_df = test_cases.copy(deep=True).reset_index(drop=True)
    dataloader = iter(get_feedback_samples(test_cases, samples, node_hash, window_size, batch_size=1))
    for case_id in range(len(fd_test_df)):
        batched_graphs,  batched_feats, _ = next(dataloader)
        scores = fd_model(batched_graphs, batched_feats).tolist()

        final_score_map = {i: scores[i] for i in range(len(scores))}
        ranks = sorted([(node, final_score_map[node_hash[node]]) for node in node_hash], key=lambda x: x[1], reverse=True)
        for i in range(len(ranks)):
            fd_test_df.loc[case_id, f'Top{i+1}'] = '%s:%s' % ranks[i]
    return fd_test_df

# train the feedback model and evaluate the model
def get_eval_df(model, cases, samples, config):
    res_dict = dict()
    node_hash, _, _ = load_init(config['path']['graph_dir'])
    fd_num = config['feedback']['sample_num']
    # test_index = - int(len(cases) * 0.3) # split the test set

    # 修复: 无重叠的数据分割
    # 确保 fd_cases 和 test_cases 完全分离：
    # - fd_cases: 用于训练反馈模型
    # - test_cases: 用于评估模型性能
    n_cases = len(cases)  # 总数据量

    if isinstance(fd_num, int):
        # fd_num 是整数：取前 fd_num 个案例作为反馈集，剩余的作为测试集
        split_pos = fd_num
        fd_cases = cases.iloc[:split_pos]
        test_cases = cases.iloc[split_pos:]
    elif isinstance(fd_num, float) and (0 < fd_num < 1):
        # fd_num 是浮点数：取前 fd_num% 个案例作为反馈集，剩余的作为测试集
        split_pos = int(n_cases * fd_num)
        fd_cases = cases.iloc[:split_pos]
        test_cases = cases.iloc[split_pos:]
    else:
        raise Exception('invalid sample_num')
    print('feedback sample nums: %s; test sample nums: %s' % (len(fd_cases), len(test_cases)))
    
    print('Using the naive model / the model with default scorer for evaluation.')
    loss_df, infer_times_ms = test(model, samples, node_hash, config['model_param']['feat_span'])
    test_df = naive_scorer(test_cases, samples, loss_df, node_hash, window_size=config['feedback']['window_size'], pre=0, suc=-0)
    res_all = evaluation(test_df, 5)
    calculate_mrr(test_df)
    # 注意：使用 test_cases 的评估结果，不重新用 cases 生成（避免数据泄漏）
    res_dict['naive_res_all'] = res_all.tolist()
    res_dict['infer_times_ms'] = infer_times_ms
    print('res_all: ', res_all)

    # print('Using the model with feedback for evaluation.')
    # fd_model = feedback(model, fd_cases, samples, node_hash, config['feedback'])
    # fd_test_df = fd_test(test_cases, fd_model, samples, node_hash, config['feedback']['window_size'])
    # res_all = evaluation(fd_test_df, 5)
    # res_dict['fd_res_all'] = res_all.tolist()
    # print('res_all: ', res_all)

    return test_df, res_dict, infer_times_ms

def evaluation(cases, k=5, use_fuzzy_matching=True):
    """
    评估模型性能，支持模糊匹配
    
    参数:
        cases: DataFrame，包含列 ['cmdb_id', 'Top1', 'Top2', ...]
        k: 评估的前 k 位排名
        use_fuzzy_matching: 是否使用模糊匹配（推荐 True）
    
    说明：
        原始数据中根因被标注为通用服务名（如 'mobservice'），
        但图中节点是具体实例（如 'mobservice1', 'mobservice2'）。
        use_fuzzy_matching=True 时，将通用名称映射到具体实例进行匹配。
    """
    
    # 服务名称到实例的映射（用于支持模糊匹配）
    SERVICE_TO_INSTANCES = {
        'dbservice': ['dbservice1', 'dbservice2'],
        'logservice': ['logservice2'],  # 注意：new_GAIA 中只有 logservice2
        'mobservice': ['mobservice1', 'mobservice2'],
        'redisservice': ['redisservice1', 'redisservice2'],
        'webservice': ['webservice1', 'webservice2'],
    }
    
    topks = np.zeros(k)
    for _, case in cases.iterrows():
        cmdb_id = case['cmdb_id']
        
        # 根据是否使用模糊匹配来确定目标节点列表
        if use_fuzzy_matching and cmdb_id in SERVICE_TO_INSTANCES:
            target_nodes = SERVICE_TO_INSTANCES[cmdb_id]
        else:
            target_nodes = [cmdb_id]
        
        for i in range(k):
            top_val = case.get(f'Top{i+1}', '')  # 获取 Top 值，若不存在则返回 ''
            if isinstance(top_val, str):
                # 检查任何目标节点是否在 Top 值中
                found = any(str(node) in top_val for node in target_nodes)
                if found:
                    topks[i:] += 1
                    break
    
    return np.round(topks / len(cases), 8)

def calculate_mrr(cases, use_fuzzy_matching=True):
    """
    计算 Mean Reciprocal Rank (MRR)，支持模糊匹配
    
    参数:
        cases: DataFrame，包含列 ['cmdb_id', 'Top1', 'Top2', ..., 'Top10']
        use_fuzzy_matching: 是否使用模糊匹配
    """
    
    # 服务名称到实例的映射（用于支持模糊匹配）
    SERVICE_TO_INSTANCES = {
        'dbservice': ['dbservice1', 'dbservice2'],
        'logservice': ['logservice2'],  # 注意：new_GAIA 中只有 logservice2
        'mobservice': ['mobservice1', 'mobservice2'],
        'redisservice': ['redisservice1', 'redisservice2'],
        'webservice': ['webservice1', 'webservice2'],
    }
    
    reciprocal_ranks = []  # 用于存储 1/Rank_i 的列表

    for _, case in cases.iterrows():
        cmdb_id = case['cmdb_id']
        
        # 根据是否使用模糊匹配来确定目标节点列表
        if use_fuzzy_matching and cmdb_id in SERVICE_TO_INSTANCES:
            target_nodes = SERVICE_TO_INSTANCES[cmdb_id]
        else:
            target_nodes = [cmdb_id]
        
        found = False
        for i in range(10):  # Top-10 范围内查找
            top_val = case.get(f'Top{i+1}', '')  # 获取 Top 值，若不存在则返回 ''
            if isinstance(top_val, str):
                # 检查任何目标节点是否在 Top 值中
                if any(str(node) in top_val for node in target_nodes):
                    reciprocal_ranks.append(1 / (i + 1))  # 计算 MRR 贡献
                    found = True
                    break
        
        if not found:
            reciprocal_ranks.append(0)  # 若根因不在 Top-10，贡献为 0
    
    mrr = np.round(np.mean(reciprocal_ranks), 8)  # 计算 MRR
    print(f'MRR: {mrr}')
    return mrr
