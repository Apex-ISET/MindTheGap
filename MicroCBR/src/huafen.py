import os
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm  # 导入进度条库
import time

# --- 配置区 ---
datasets = ["OB", "TT"]
seeds = [42, 123, 777, 2024, 99]
work_dir = Path("./rq1_final_results")
base_script = "run_rq2_multimodal_repro.py"

# --- 1. 运行实验阶段 ---
print("\n" + "="*20 + " 阶段 1: 运行全量实验 " + "="*20)
# 创建外层进度条：迭代种子
seed_pbar = tqdm(seeds, desc="总进度 (种子计数)", unit="seed")

for seed in seed_pbar:
    # 更新进度条左侧描述文字
    seed_pbar.set_description(f"正在处理 Seed: {seed}")
    
    dataset_str = ",".join(datasets)
    # 为了不让子脚本的输出冲乱进度条，我们将输出重定向到空设备或日志文件
    # 如果你想看实时输出，可以去掉后面的 > /dev/null 2>&1
    cmd = f"python3 {base_script} --datasets {dataset_str} --seed {seed} --work_dir {work_dir}_seed{seed} --train_ratio 0.8 --force_rebuild "
    
    exit_code = os.system(cmd)
    
    if exit_code != 0:
        tqdm.write(f" [警告] Seed {seed} 运行出错，请检查日志。")

# --- 2. 自动汇总结果阶段 ---
print("\n" + "="*20 + " 阶段 2: 汇总并计算均值 " + "="*20)
# 创建进度条：迭代数据集
ds_pbar = tqdm(datasets, desc="汇总数据集", unit="dataset")

for ds in ds_pbar:
    ds_pbar.set_description(f"计算平均值: {ds}")
    all_runs = []
    
    for seed in seeds:
        actual_path = Path(f"{work_dir}_seed{seed}") / ds / "rq1_per_fault_long.csv"
        
        if actual_path.exists():
            all_runs.append(pd.read_csv(actual_path))
    
    if not all_runs:
        tqdm.write(f" [错误] 未找到数据集 {ds} 的实验结果文件。")
        continue

    combined = pd.concat(all_runs)
    numeric_cols = ['HR@1', 'HR@3', 'HR@5']
    final_avg = combined.groupby(['modality', 'fault_type'])[numeric_cols].mean().reset_index()

    output_name = f"Final_Report_Average_{ds}.csv"
    final_avg.to_csv(output_name, index=False)
    
    # 使用 tqdm.write 可以在不破坏进度条的情况下打印信息
    tqdm.write(f" [OK] {ds} 汇总完成 -> {output_name}")

print("\n" + "="*50)
print(" 所有任务已圆满完成！")
print("="*50)