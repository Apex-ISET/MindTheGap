import pandas as pd
import os
import numpy as np

def process_groundtruth_data(base_dir=None, output_dir=None):
    # 1. 读取所有groundtruth.csv文件
    base_dir = base_dir or os.environ.get("AIOPS_GT_DIR", "datasets/NewDataset/aiops")
    all_dfs = []
    
    # 遍历aiops目录下所有日期子目录
    for date_dir in sorted(os.listdir(base_dir)):  # 按日期排序
        date_path = os.path.join(base_dir, date_dir)
        if os.path.isdir(date_path):
            gt_file = os.path.join(date_path, "groundtruth.csv")
            if os.path.exists(gt_file):
                try:
                    df = pd.read_csv(gt_file)
                    df['date'] = date_dir  # 添加日期列
                    all_dfs.append(df)
                except Exception as e:
                    print(f"读取 {gt_file} 失败: {str(e)}")
    
    if not all_dfs:
        raise FileNotFoundError("未找到任何有效的groundtruth.csv文件")
    
    # 2. 合并所有数据
    combined_df = pd.concat(all_dfs, ignore_index=True)
    
    # 3. 添加从0开始的索引列作为第一列
    combined_df.reset_index(drop=True, inplace=True)
    combined_df.index.name = 'index'  # 设置索引列名称
    combined_df = combined_df.reset_index()  # 将索引转为普通列
    
    # 4. 添加data_type列 (前80%为train，后20%为test)
    combined_df = combined_df.sort_values('st_time')  # 按开始时间排序
    split_idx = int(len(combined_df) * 0.7)
    combined_df['data_type'] = ['train'] * split_idx + ['test'] * (len(combined_df) - split_idx)

    # # 4. 随机选择60%作为train，40%作为test（不改变数据顺序）
    # total_rows = len(combined_df)
    # train_size = int(total_rows * 0.8)
    
    # # 随机选择train的索引（不改变数据顺序）
    # train_indices = np.random.choice(total_rows, size=train_size, replace=False)
    
    # # 初始化data_type为test
    # combined_df['data_type'] = 'test'
    
    # # 将选中的索引标记为train
    # combined_df.loc[train_indices, 'data_type'] = 'train'
    
    # 5. 调整列顺序，确保index是第一列
    cols = ['index'] + [col for col in combined_df if col != 'index']
    combined_df = combined_df[cols]
    
    # 6. 按照index列从小到大排序
    combined_df = combined_df.sort_values('index')
    
    # 7. 保存处理后的数据
    output_dir = output_dir or base_dir
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "allgroundtruth.csv")
    combined_df.to_csv(output_path, index=False)  # 不保存pandas默认索引
    
    print(f"数据处理完成，结果已保存到 {output_path}")
    # print(f"总记录数: {len(combined_df)} (train: {split_idx}, test: {len(combined_df)-split_idx})")
    
    return combined_df

if __name__ == "__main__":
    import sys
    in_dir = sys.argv[1] if len(sys.argv) > 1 else None
    out_dir = sys.argv[2] if len(sys.argv) > 2 else None
    try:
        result_df = process_groundtruth_data(in_dir, out_dir)
        print("\n处理后的数据样例:")
        print(result_df.head())
    except Exception as e:
        print(f"处理失败: {str(e)}")