"""
修复方案：支持通用服务名到具体实例的模糊匹配

这是一个实用的评估函数，适用于原始数据中根因是通用服务名称、
但图中节点是具体实例的情况。
"""

import numpy as np
import pandas as pd

# 服务名称到实例的映射
# 注意：logservice 在 new_GAIA 数据中只有 logservice2（没有 logservice1）
SERVICE_TO_INSTANCES = {
    'dbservice': ['dbservice1', 'dbservice2'],
    'logservice': ['logservice2'],  # 只有 logservice2
    'mobservice': ['mobservice1', 'mobservice2'],
    'redisservice': ['redisservice1', 'redisservice2'],
    'webservice': ['webservice1', 'webservice2'],
}

def evaluation_with_fuzzy_matching(cases, k=5):
    """
    改进的评估函数：支持通用服务名到具体实例的模糊匹配
    
    算法：
    对于每个案例，如果 cmdb_id 是通用服务名称，则检查该服务类型的所有实例
    是否出现在前 k 位中。只要任何一个实例被找到，就认为根因被找到。
    
    参数：
        cases: DataFrame，包含列 ['cmdb_id', 'Top1', 'Top2', 'Top3', 'Top4', 'Top5']
        k: 评估的前 k 位排名
    
    返回：
        ndarray，shape (k,)，每个位置的 HR 值
    """
    topks = np.zeros(k)
    
    for _, case in cases.iterrows():
        cmdb_id = case['cmdb_id']
        
        # 获取目标节点列表
        # 如果是通用服务名，则包含所有实例
        # 否则，检查是否可以通过从完整名称（如 mobservice1）提取来匹配
        if cmdb_id in SERVICE_TO_INSTANCES:
            target_nodes = SERVICE_TO_INSTANCES[cmdb_id]
        else:
            target_nodes = [cmdb_id]
        
        # 检查前 k 位中是否有任何目标节点
        for i in range(k):
            top_val = case.get(f'Top{i+1}', '')
            if isinstance(top_val, str):
                # 检查任何目标节点是否在前 i+1 位中
                for node in target_nodes:
                    if str(node) in str(top_val):
                        topks[i:] += 1
                        break  # 找到一个即可
    
    return np.round(topks / len(cases), 8)


def analyze_root_cause_mapping():
    """
    分析原始数据中的根因映射情况
    """
    import pandas as pd
    from utils.public_functions import load_init
    
    # 加载数据
    cases = pd.read_csv("data/new_GAIA/cases.csv")
    node_hash, _, _ = load_init("data/new_GAIA/graphs_info/")
    
    print("=" * 80)
    print("根因映射分析")
    print("=" * 80)
    
    print(f"\n图中的节点: {sorted(node_hash.keys())}")
    print(f"\n原始数据中的根因分布:")
    
    all_root_causes = {}
    for fault_type in cases['failure_type'].unique():
        ft_data = cases[cases['failure_type'] == fault_type]
        root_causes = ft_data['cmdb_id'].unique()
        all_root_causes[fault_type] = root_causes
        
        print(f"\n{fault_type}:")
        for rc in root_causes:
            count = len(ft_data[ft_data['cmdb_id'] == rc])
            instances = SERVICE_TO_INSTANCES.get(rc, [rc])
            print(f"  {rc} ({count} 案例) → {instances}")
    
    print("\n" + "=" * 80)
    print("建议的处理方式")
    print("=" * 80)
    print("""
1. 对所有故障类型使用模糊匹配评估
   - 这样可以兼容原始数据中的通用服务名称

2. 如果需要精确映射，需要：
   - 从原始数据来源确定每个案例的确切根因实例
   - 修改 cases.csv 中的 cmdb_id 为具体实例名称
   - 这需要了解数据的生成过程

3. 当前可行方案：
   - 使用 evaluation_with_fuzzy_matching() 替换原始的 evaluation()
   - 重新运行所有 35 个实验
   - 观察结果是否改变
    """)


if __name__ == "__main__":
    analyze_root_cause_mapping()
