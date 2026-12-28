#!/usr/bin/env python3
"""
MicroCBR 多模态分别评估脚本 (支持按模态统计)
"""
import argparse
import os
import sys
import yaml
import logging
import csv
from pathlib import Path
import contextlib
from collections import defaultdict
import traceback
import numpy as np
import re

def represent_numpy_float(representer, value): return representer.represent_float(float(value))
def represent_numpy_int(representer, value): return representer.represent_int(int(value))
yaml.add_representer(np.float64, represent_numpy_float)
yaml.add_representer(np.int64, represent_numpy_int)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("microcbr_eval")

@contextlib.contextmanager
def temp_cwd(path):
    """临时切换工作目录的黑科技，专治原代码里写死的相对路径"""
    old = os.getcwd()
    try: 
        os.chdir(path)
        yield
    finally: 
        os.chdir(old)

def load_yaml_or_json(path):
    try:
        with open(path, 'r', encoding='utf-8') as f: return yaml.safe_load(f)
    except Exception: return None

def get_true_label(parsed_yaml):
    if parsed_yaml and isinstance(parsed_yaml, dict):
        for key in ('groundtruth', 'ground_truth', 'label', 'fault', 'type'):
            if key in parsed_yaml: return str(parsed_yaml[key]).strip()
    return None

def get_modalities_from_fingerprint(parsed_yaml):
    """从指纹中提取有哪些模态"""
    modalities = []
    if parsed_yaml and isinstance(parsed_yaml, dict):
        if parsed_yaml.get('anomalies'):
            anomalies = parsed_yaml['anomalies']
            if anomalies.get('traces'): modalities.append('trace')
            if anomalies.get('metrics'): modalities.append('metric')
            if anomalies.get('logs'): modalities.append('log')
    return modalities

def get_modality_combination_name(modalities):
    """将模态列表转换为组合名称，如 ['trace','metric'] -> 'TM' """
    modality_map = {'trace': 'T', 'metric': 'M', 'log': 'L'}
    sorted_modes = sorted(modalities)  # 保证顺序一致
    return ''.join(modality_map.get(m, '') for m in sorted_modes)

def compute_per_type_stats(results, target_k_list=[1, 3, 5]):
    grouped_results = defaultdict(list)
    for r in results:
        if r.get('true_label'): grouped_results[r['true_label']].append(r)
    type_stats = {}
    for fault_type, items in grouped_results.items():
        total = len(items)
        stats = {'total': total}
        for k in target_k_list:
            hits = sum(1 for r in items if fault_type in r.get('ranked_types', [])[:k])
            stats[f'HR@{k}'] = hits / total if total > 0 else 0.0
        type_stats[fault_type] = stats
    return type_stats

def safe_load_fingerprint(reasoner, fpath_obj, cmd_dir=None):
    """安全的指纹加载器，强制进入 cmd_dir 以满足 reasoning.py 的苛刻要求"""
    fpath_str = str(fpath_obj.resolve()) # 使用绝对路径，防止切目录后找不到文件
    
    # 强制切换到 microcbr_path 目录下执行加载，这样它就能找到 ./CMD.yaml 了
    if cmd_dir and Path(cmd_dir).is_dir():
        with temp_cwd(cmd_dir):
            try: 
                reasoner.load_fingerprint(fpath_str)
                return True
            except Exception as e:
                print(f"[Debug] 路径加载失败 {fpath_obj.name}: {e}")
                
            # 备用方案：通过字典加载
            parsed = load_yaml_or_json(fpath_str)
            if parsed:
                try: 
                    reasoner.load_fingerprint(parsed)
                    return True
                except Exception as e2: 
                    print(f"[Debug] 字典加载失败 {fpath_obj.name}: {e2}")
    return False

def filter_results_by_modality(all_results, target_modality_name):
    """筛选指定模态组合的结果"""
    filtered = []
    for r in all_results:
        if r.get('modality_name') == target_modality_name:
            filtered.append(r)
    return filtered

def train_kb_from_dir(train_dir: Path, kb_module) -> object:
    logger.info(f"--- 训练阶段开始 ---")
    train_files = sorted([p for p in train_dir.rglob("*.yaml") if p.is_file()])
    if not train_files: return None

    new_kb_data = {}
    for fpath in train_files:
        parsed = load_yaml_or_json(fpath)
        true_label = get_true_label(parsed)
        anomalies = parsed.get('anomalies') if parsed else None

        if true_label and anomalies:
            if true_label not in new_kb_data: new_kb_data[true_label] = []
            new_case = {
                'index': len(new_kb_data[true_label]),
                'experiment': f"train_{fpath.stem}",
                'instance_related': False,
                'anomalies': anomalies
            }
            new_kb_data[true_label].append(new_case)
    
    if not new_kb_data: return None
        
    kb_instance = kb_module.KB()
    kb_instance.kb = new_kb_data
    kb_instance._score_fingerprint() 
    logger.info("--- 训练阶段结束 ---")
    return kb_instance

def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", required=True, type=Path)
    parser.add_argument("--test_dir", required=True, type=Path)
    parser.add_argument("--microcbr_path", "-m", required=True, type=Path)
    parser.add_argument("--cmd_path", "-c", required=False, type=Path)
    parser.add_argument("--out_dir", "-o", required=False, default="./diagnosis_results", type=Path)
    parser.add_argument("--split_by_modality", action='store_true', default=False, 
                        help="按模态分别统计（用于多模态实验）")
    args = parser.parse_args(argv)

    sys.path.insert(0, str(args.microcbr_path))
    # 如果没指定 cmd_path，默认使用 microcbr_path (CMD.yaml 所在目录)
    cmd_dir = os.path.dirname(os.path.abspath(args.cmd_path)) if args.cmd_path and args.cmd_path.exists() else str(args.microcbr_path)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import kb as kb_module
        import reasoning as reasoning_module
    except ImportError as e: logger.error(f"导入失败: {e}"); return 3

    kb = train_kb_from_dir(args.train_dir, kb_module)
    if kb is None: return 1

    logger.info(f"\n--- 评估阶段开始 ---")
    
    test_files = sorted([p for p in args.test_dir.rglob("*.yaml") if p.is_file()])
    
    if len(test_files) == 0:
        logger.error("测试集为空！")
        return 1

    Reasoner = reasoning_module.Reasoner
    detailed_results = []; skipped = 0

    for fpath in test_files:
        try:
            reasoner = Reasoner(kb)
            # 传入 fpath 对象本身，让安全加载器去处理路径
            if not safe_load_fingerprint(reasoner, fpath, cmd_dir):
                skipped += 1; continue
            
            reasoner.reasoning()
            type_scores = dict(getattr(reasoner, 'type_scores', {}) or {})
            ranked_types = [t for t, s in sorted(type_scores.items(), key=lambda x: x[1], reverse=True)]
            
            true_label = get_true_label(load_yaml_or_json(fpath))
            
            # 提取模态信息（如果开启了按模态分开统计）
            modality_name = None
            if args.split_by_modality:
                parsed_yaml = load_yaml_or_json(fpath)
                modalities = get_modalities_from_fingerprint(parsed_yaml)
                modality_name = get_modality_combination_name(modalities)
            
            detailed_results.append({
                'file': fpath.name, 'true_label': true_label,
                'ranked_types': ranked_types,
                'modality_name': modality_name
            })
        except Exception as e: 
            print(f"[异常崩溃] 处理 {fpath.name} 时崩溃: {e}")
            skipped += 1; continue

    logger.info(f"处理完毕。共 {len(test_files)} 个，成功评估 {len(detailed_results)} 个，跳过 {skipped} 个。")

    if args.split_by_modality:
        # 按模态分组统计
        modality_results = defaultdict(list)
        for r in detailed_results:
            if r.get('modality_name'):
                modality_results[r['modality_name']].append(r)
        
        logger.info("="*80)
        all_modality_names = sorted(modality_results.keys())
        
        # 为每个模态分别生成报告
        for modality_name in all_modality_names:
            modal_results = modality_results[modality_name]
            per_type_stats = compute_per_type_stats(modal_results, target_k_list=[1, 3, 5])
            
            print(f"\n{'-'*20} 【{modality_name}模态】 按故障类型细粒度命中率 (HR@1, HR@3, HR@5) {'-'*20}")
            print(f"{'故障类型 (Fault Type)':<35} | {'样本数':<6} | {'HR@1':<8} | {'HR@3':<8} | {'HR@5':<8}")
            print("-" * 85)
            for fault_type, stats in sorted(per_type_stats.items()):
                print(f"{fault_type:<35} | {stats['total']:<6} | {stats['HR@1']:.2%}   | {stats['HR@3']:.2%}   | {stats['HR@5']:.2%}")
            print("-" * 85)
            
            # 写入模态对应的 CSV
            csv_path = args.out_dir / f"per_type_accuracy_report_{modality_name}.csv"
            with open(csv_path, 'w', newline='', encoding='utf-8') as cf:
                writer = csv.writer(cf)
                writer.writerow(['fault_type', 'metric', 'accuracy_score', 'sample_count'])
                for fault_type, stats in sorted(per_type_stats.items()):
                    writer.writerow([fault_type, 'HR@1', f"{stats['HR@1']:.4f}", stats['total']])
                    writer.writerow([fault_type, 'HR@3', f"{stats['HR@3']:.4f}", stats['total']])
                    writer.writerow([fault_type, 'HR@5', f"{stats['HR@5']:.4f}", stats['total']])
            logger.info(f"✓ 已保存 {modality_name} 模态报告: {csv_path}")
    else:
        # 原始的整体统计
        per_type_stats = compute_per_type_stats(detailed_results, target_k_list=[1, 3, 5])
        
        # 写入 CSV
        csv_path = args.out_dir / "per_type_accuracy_report.csv"
        with open(csv_path, 'w', newline='', encoding='utf-8') as cf:
            writer = csv.writer(cf)
            writer.writerow(['fault_type', 'metric', 'accuracy_score', 'sample_count'])
            for fault_type, stats in sorted(per_type_stats.items()):
                writer.writerow([fault_type, 'HR@1', f"{stats['HR@1']:.4f}", stats['total']])
                writer.writerow([fault_type, 'HR@3', f"{stats['HR@3']:.4f}", stats['total']])
                writer.writerow([fault_type, 'HR@5', f"{stats['HR@5']:.4f}", stats['total']])

        logger.info("="*80)
        print("\n" + "-"*20 + " 按故障类型细粒度命中率 (HR@1, HR@3, HR@5) " + "-"*20)
        print(f"{'故障类型 (Fault Type)':<35} | {'样本数':<6} | {'HR@1':<8} | {'HR@3':<8} | {'HR@5':<8}")
        print("-" * 75)
        for fault_type, stats in sorted(per_type_stats.items()):
            print(f"{fault_type:<35} | {stats['total']:<6} | {stats['HR@1']:.2%}   | {stats['HR@3']:.2%}   | {stats['HR@5']:.2%}")
        print("-" * 75)
    return 0

if __name__ == "__main__":
    sys.exit(main())










































# # v1.0
# # #!/usr/bin/env python3
# # """
# # MicroCBR 批量训练与评估脚本 (V2.2 - Final Self-Contained)

# # 功能:
# # - 支持标准的训练/测试集评估流程。
# # - 可选地从一个训练指纹目录扩充知识库并重新计算权重。
# # - 在一个独立的测试指纹目录上进行性能评估。
# # - 优先从指纹文件内的 `groundtruth` 字段读取真实标签，评估更可靠。
# # - 修复了 YAML 输出中可能存在的 numpy 类型问题。
# # - 提供了更清晰的命令行总结报告。
# # - [修复] 确保所有辅助函数都被定义。

# # 使用方法:
# #   python3 test.py \
# #     --train_dir /path/to/train_fingerprints \
# #     --test_dir /path/to/test_fingerprints \
# #     --kb_path /path/to/base_KNOWLEDGE_BASE.yaml \
# #     --microcbr_path /path/to/microCBR \
# #     --out_dir ./eval_results
# # """
# import argparse
# import os
# import sys
# import yaml
# import logging
# import csv
# from pathlib import Path
# import contextlib
# import numpy as np

# # --- [修复] 确保所有辅助函数都存在 ---

# # 1. YAML 序列化修复
# def represent_numpy_float(representer, value): return representer.represent_float(float(value))
# def represent_numpy_int(representer, value): return representer.represent_int(int(value))
# yaml.add_representer(np.float64, represent_numpy_float)
# yaml.add_representer(np.int64, represent_numpy_int)

# # 2. 日志配置
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# logger = logging.getLogger("microcbr_eval")

# # 3. 临时切换工作目录的上下文管理器
# @contextlib.contextmanager
# def temp_cwd(path):
#     old = os.getcwd()
#     try:
#         os.chdir(path)
#         yield
#     finally:
#         os.chdir(old)

# # 4. 安全加载 YAML 的函数
# def load_yaml_or_json(path):
#     try:
#         with open(path, 'r', encoding='utf-8') as f:
#             return yaml.safe_load(f)
#     except Exception:
#         return None

# # 5. [关键] 计算 Top-K 准确率和 MRR 的函数
# def compute_topk_stats(results, kb_types, max_k=35):
#     total = len([r for r in results if r.get('true_label')])
#     if total == 0:
#         return {}, 0.0, 0
    
#     max_k = min(max_k, len(kb_types))
#     stats = {}
#     for k in range(1, max_k + 1):
#         hit = sum(1 for r in results if r.get('true_label') and r['true_label'] in r.get('ranked_types', [])[:k])
#         stats[k] = hit / total if total > 0 else 0.0
    
#     rr_sum = 0.0
#     for r in results:
#         if not r.get('true_label'):
#             continue
#         try:
#             rank = r.get('ranked_types', []).index(r['true_label']) + 1
#             rr_sum += 1.0 / rank
#         except ValueError:
#             rr_sum += 0.0 # Label not found in ranked list
            
#     mrr = rr_sum / total if total > 0 else 0.0
#     return stats, mrr, total

# # 6. 安全加载指纹的函数 (处理 CMD.yaml 依赖)
# def safe_load_fingerprint_with_cmddir(reasoner, fpath, cmd_dir=None):
#     try:
#         reasoner.load_fingerprint(fpath)
#         return True
#     except Exception:
#         pass # Fallback to other methods
    
#     parsed = load_yaml_or_json(fpath)
#     if cmd_dir and Path(cmd_dir).is_dir():
#         with temp_cwd(cmd_dir):
#             try:
#                 reasoner.load_fingerprint(fpath)
#                 return True
#             except Exception:
#                 if parsed:
#                     try:
#                         reasoner.load_fingerprint(parsed)
#                         return True
#                     except Exception:
#                         pass
                        
#     logger.error(f"未能加载指纹，将跳过: {fpath}")
#     return False

# # 7. 从指纹文件中获取真实标签的函数
# def get_true_label(parsed_yaml, fpath):
#     if parsed_yaml and isinstance(parsed_yaml, dict):
#         for key in ('groundtruth', 'ground_truth', 'label', 'fault', 'type'):
#             if key in parsed_yaml:
#                 return str(parsed_yaml[key])
#     return None

# # 8. 从训练集扩充知识库的函数
# def augment_kb_from_dir(kb, train_dir: Path):
#     logger.info(f"开始从目录 {train_dir} 扩充知识库...")
#     train_files = sorted([p for p in train_dir.rglob("*.yaml") if p.is_file()])
#     added_count = 0

#     for fpath in train_files:
#         parsed = load_yaml_or_json(fpath)
#         true_label = get_true_label(parsed, fpath)
#         anomalies = parsed.get('anomalies') if parsed else None

#         if true_label and anomalies and true_label in kb.kb:
#             max_index = max([case.get('index', -1) for case in kb.kb[true_label]] + [-1])
#             new_case = {
#                 'index': max_index + 1,
#                 'experiment': f"gaia_{fpath.stem}",
#                 'instance_related': False,
#                 'anomalies': anomalies
#             }
#             kb.kb[true_label].append(new_case)
#             added_count += 1
    
#     if added_count > 0:
#         logger.info(f"成功添加 {added_count} 个新案例到知识库。")
#         logger.info("重要：正在根据扩充后的知识库重新计算特征权重...")
#         kb._score_fingerprint()
#         logger.info("权重计算完成。")
#     else:
#         logger.warning("在训练目录中未找到可供添加的有效案例。")
#     return kb

# # --- 主函数 ---
# def main(argv=None):
#     parser = argparse.ArgumentParser(description="MicroCBR 批量训练与评估脚本 (V2.2)")
#     parser.add_argument("--train_dir", required=False, type=Path, help="【训练集】用于扩充知识库的指纹目录（可选）。")
#     parser.add_argument("--test_dir", required=True, type=Path, help="【测试集】用于评估性能的指纹目录。")
#     parser.add_argument("--microcbr_path", "-m", required=True, type=Path, help="microcbr 模块目录")
#     parser.add_argument("--kb_path", "-k", required=True, type=Path, help="基础知识库 KNOWLEDGE_BASE.yaml 的路径。")
#     parser.add_argument("--cmd_path", "-c", required=False, type=Path, help="CMD.yaml 的绝对路径（可选）。")
#     parser.add_argument("--out_dir", "-o", required=False, default="./diagnosis_eval_results", type=Path, help="输出目录")
#     args = parser.parse_args(argv)

#     if not args.test_dir.is_dir(): logger.error(f"测试目录不存在: {args.test_dir}"); return 2
#     if not args.microcbr_path.is_dir(): logger.error(f"microcbr 模块目录不存在: {args.microcbr_path}"); return 2
#     if not args.kb_path.is_file(): logger.error(f"基础知识库文件不存在: {args.kb_path}"); return 2
#     sys.path.insert(0, str(args.microcbr_path))
    
#     cmd_dir = os.path.dirname(os.path.abspath(args.cmd_path)) if args.cmd_path and args.cmd_path.exists() else None

#     try:
#         import kb as kb_module
#         import reasoning as reasoning_module
#     except ImportError as e: logger.error(f"无法导入 kb 或 reasoning 模块: {e}"); return 3

#     logger.info(f"加载基础知识库: {args.kb_path}")
#     kb = kb_module.KB()
#     kb.load(args.kb_path)

#     if args.train_dir:
#         if not args.train_dir.is_dir(): logger.error(f"训练目录不存在: {args.train_dir}"); return 2
#         kb = augment_kb_from_dir(kb, args.train_dir)
    
#     kb_types = list(kb.kb.keys()) if hasattr(kb, 'kb') and kb.kb else []
#     logger.info(f"最终用于评估的知识库包含 {len(kb_types)} 个故障大类。")
    
#     test_files = sorted([p for p in args.test_dir.rglob("*.yaml") if p.is_file()])
#     logger.info(f"将在测试集 {args.test_dir} 的 {len(test_files)} 个指纹文件上进行评估。")

#     Reasoner = reasoning_module.Reasoner
#     detailed_results = []; skipped = 0

#     for fpath in test_files:
#         try:
#             reasoner = Reasoner(kb)
#             ok = safe_load_fingerprint_with_cmddir(reasoner, str(fpath), cmd_dir or str(args.microcbr_path))
#             if not ok: skipped += 1; continue
            
#             reasoner.reasoning()
#             type_scores = dict(getattr(reasoner, 'type_scores', {}) or {})
#             ranked_types = [t for t, s in sorted(type_scores.items(), key=lambda x: x[1], reverse=True)]
            
#             parsed = load_yaml_or_json(fpath)
#             true_label = get_true_label(parsed, fpath)

#             detailed_results.append({
#                 'file': os.path.basename(fpath),
#                 'true_label': true_label,
#                 'ranked_types': ranked_types,
#                 'top1_guess': ranked_types[0] if ranked_types else None,
#                 'top1_correct': (true_label == ranked_types[0]) if ranked_types and true_label else False,
#             })
#         except Exception as e:
#             logger.exception(f"处理文件时异常，跳过: {fpath} -> {e}"); skipped += 1; continue

#     max_k = min(10, len(kb_types) if kb_types else 10)
#     # 再次确保调用的是定义好的函数
#     topk_stats, mrr, total = compute_topk_stats(detailed_results, kb_types, max_k=max_k)

#     args.out_dir.mkdir(parents=True, exist_ok=True)
#     with open(args.out_dir / "diagnostics_detailed.yaml", 'w', encoding='utf-8') as f:
#         yaml.dump({'meta': {'total_files': len(test_files), 'skipped': skipped, 'evaluated': total}, 'results': detailed_results}, f, default_flow_style=False)
#     with open(args.out_dir / "accuracy_report.csv", 'w', newline='', encoding='utf-8') as cf:
#         writer = csv.writer(cf); writer.writerow(['k', 'accuracy']);
#         for k, acc in sorted(topk_stats.items()): writer.writerow([k, f"{acc:.4f}"])

#     logger.info("="*80)
#     logger.info(f"评估完成！结果已保存至: {args.out_dir.resolve()}")
#     logger.info(f"总计: {len(test_files)} | 已评估: {total} | 已跳过: {skipped}")
#     logger.info(f"MRR (Mean Reciprocal Rank): {mrr:.4f}")
#     print("--- Top-K Accuracy ---")
#     for k, acc in sorted(topk_stats.items()):
#         print(f"  Top-{k:<2}: {acc:.2%}")
#     logger.info("="*80)
#     return 0

# if __name__ == "__main__":
#     sys.exit(main())
 
 

# """
# 功能:
# - [核心修改] 实现标准的“先训练后测试”流程。
# - **训练阶段**: 从一个训练指纹目录(--train_dir) **从零开始构建一个全新的知识库**。
# - **保存知识库**: 将训练得出的知识库保存到文件, 方便复用和分析。
# - **评估阶段**: 使用新生成的知识库, 在一个独立的测试指纹目录(--test_dir)上进行性能评估。
# - 保持了 V2.2 的所有优点, 如可靠的评估指标计算、YAML 修复等。

# 使用方法:
#   python3 train_and_eval.py \
#     --train_dir /path/to/train_fingerprints \
#     --test_dir /path/to/test_fingerprints \
#     --microcbr_path /path/to/microCBR \
#     --out_dir ./eval_results
# """
# import argparse
# import os
# import sys
# import yaml
# import logging
# import csv
# from pathlib import Path
# import contextlib
# import numpy as np

# # --- 辅助函数 (与 V2.2 相同, 无需修改) ---

# # 1. YAML 序列化修复
# def represent_numpy_float(representer, value): return representer.represent_float(float(value))
# def represent_numpy_int(representer, value): return representer.represent_int(int(value))
# yaml.add_representer(np.float64, represent_numpy_float)
# yaml.add_representer(np.int64, represent_numpy_int)

# # 2. 日志配置
# logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# logger = logging.getLogger("microcbr_train_eval")

# # 3. 临时切换工作目录的上下文管理器
# @contextlib.contextmanager
# def temp_cwd(path):
#     old = os.getcwd()
#     try:
#         os.chdir(path)
#         yield
#     finally:
#         os.chdir(old)

# # 4. 安全加载 YAML 的函数
# def load_yaml_or_json(path):
#     try:
#         with open(path, 'r', encoding='utf-8') as f:
#             return yaml.safe_load(f)
#     except Exception:
#         return None

# # 5. 计算 Top-K 准确率和 MRR 的函数
# def compute_topk_stats(results, kb_types, max_k=35):
#     total = len([r for r in results if r.get('true_label')])
#     if total == 0:
#         return {}, 0.0, 0
    
#     max_k = min(max_k, len(kb_types))
#     stats = {}
#     for k in range(1, max_k + 1):
#         hit = sum(1 for r in results if r.get('true_label') and r['true_label'] in r.get('ranked_types', [])[:k])
#         stats[k] = hit / total if total > 0 else 0.0
    
#     rr_sum = 0.0
#     for r in results:
#         if not r.get('true_label'):
#             continue
#         try:
#             rank = r.get('ranked_types', []).index(r['true_label']) + 1
#             rr_sum += 1.0 / rank
#         except ValueError:
#             rr_sum += 0.0
            
#     mrr = rr_sum / total if total > 0 else 0.0
#     return stats, mrr, total

# # 6. 安全加载指纹的函数
# def safe_load_fingerprint_with_cmddir(reasoner, fpath, cmd_dir=None):
#     try:
#         reasoner.load_fingerprint(fpath)
#         return True
#     except Exception: pass
    
#     if cmd_dir and Path(cmd_dir).is_dir():
#         with temp_cwd(cmd_dir):
#             try:
#                 reasoner.load_fingerprint(fpath)
#                 return True
#             except Exception: pass
                        
#     logger.error(f"未能加载指紋，將跳過: {fpath}")
#     return False

# # 7. 从指纹文件中获取真实标签的函数
# def get_true_label(parsed_yaml):
#     if parsed_yaml and isinstance(parsed_yaml, dict):
#         # 优先使用 'groundtruth'
#         for key in ('groundtruth', 'ground_truth', 'label', 'fault', 'type'):
#             if key in parsed_yaml:
#                 return str(parsed_yaml[key])
#     return None

# # --- [核心修改] 新增的训练函数 ---
# def train_kb_from_dir(train_dir: Path, kb_module) -> object:
#     """
#     从训练目录中的指纹文件 **从零开始** 构建一个新的知识库实例。
#     """
#     logger.info(f"--- 训练阶段开始 ---")
#     logger.info(f"从目录 {train_dir} 构建新知识库...")
    
#     train_files = sorted([p for p in train_dir.rglob("*.yaml") if p.is_file()])
#     if not train_files:
#         logger.error(f"训练目录 {train_dir} 中未找到任何 .yaml 指纹文件。")
#         return None

#     # 创建一个空的知识库结构
#     new_kb_data = {}
    
#     for fpath in train_files:
#         parsed = load_yaml_or_json(fpath)
#         true_label = get_true_label(parsed)
#         anomalies = parsed.get('anomalies') if parsed else None

#         if true_label and anomalies:
#             # 如果这是第一次见到这个故障类型, 初始化一个空列表
#             if true_label not in new_kb_data:
#                 new_kb_data[true_label] = []
            
#             # 创建一个新的案例 (case)
#             new_case = {
#                 'index': len(new_kb_data[true_label]), # 索引就是当前列表的长度
#                 'experiment': f"train_{fpath.stem}",
#                 'instance_related': False,
#                 'anomalies': anomalies
#             }
#             new_kb_data[true_label].append(new_case)
    
#     if not new_kb_data:
#         logger.error("在训练目录中未能构建任何有效的知识库案例。")
#         return None
        
#     # 创建一个 KB 实例并加载我们刚刚构建的数据
#     kb_instance = kb_module.KB()
#     kb_instance.kb = new_kb_data
    
#     logger.info(f"知识库构建完成。共发现 {len(new_kb_data)} 种故障类型。")
#     logger.info("正在根据训练出的知识库计算特征权重...")
#     kb_instance._score_fingerprint() # 这是关键一步, 计算权重
#     logger.info("权重计算完成。")
#     logger.info(f"--- 训练阶段结束 ---")
    
#     return kb_instance

# # --- 主函数 ---
# def main(argv=None):
#     # --- [核心修改] 更新命令行参数 ---
#     parser = argparse.ArgumentParser(description="MicroCBR 训练与评估脚本 (V3.0)")
#     parser.add_argument("--train_dir", required=True, type=Path, help="【训练集】用于构建新知识库的指纹目录。")
#     parser.add_argument("--test_dir", required=True, type=Path, help="【测试集】用于评估性能的指纹目录。")
#     parser.add_argument("--microcbr_path", "-m", required=True, type=Path, help="microcbr 模块目录")
#     parser.add_argument("--cmd_path", "-c", required=False, type=Path, help="CMD.yaml 的绝对路径（可选）。")
#     parser.add_argument("--out_dir", "-o", required=False, default="./diagnosis_eval_results", type=Path, help="输出目录")
#     # 不再需要 --kb_path 作为输入
#     args = parser.parse_args(argv)

#     # --- 校验路径 ---
#     if not args.train_dir.is_dir(): logger.error(f"训练目录不存在: {args.train_dir}"); return 2
#     if not args.test_dir.is_dir(): logger.error(f"测试目录不存在: {args.test_dir}"); return 2
#     if not args.microcbr_path.is_dir(): logger.error(f"microcbr 模块目录不存在: {args.microcbr_path}"); return 2
#     sys.path.insert(0, str(args.microcbr_path))
    
#     cmd_dir = os.path.dirname(os.path.abspath(args.cmd_path)) if args.cmd_path and args.cmd_path.exists() else None
#     args.out_dir.mkdir(parents=True, exist_ok=True)

#     try:
#         import kb as kb_module
#         import reasoning as reasoning_module
#     except ImportError as e: logger.error(f"无法导入 kb 或 reasoning 模块: {e}"); return 3

#     # --- [核心修改] 调用新的训练函数 ---
#     kb = train_kb_from_dir(args.train_dir, kb_module)
#     if kb is None:
#         logger.error("知识库训练失败, 评估流程终止。")
#         return 1

#     # 将训练好的知识库保存到输出目录, 方便检查
#     trained_kb_path = args.out_dir / "generated_knowledge_base.yaml"
#     with open(trained_kb_path, 'w', encoding='utf-8') as f:
#         yaml.dump(kb.kb, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
#     logger.info(f"训练得到的知识库已保存至: {trained_kb_path}")
    
#     # --- 评估阶段 (与 V2.2 逻辑基本相同, 但使用新生成的 kb) ---
#     logger.info(f"\n--- 评估阶段开始 ---")
#     kb_types = list(kb.kb.keys())
#     logger.info(f"使用训练出的知识库 (包含 {len(kb_types)} 个故障大类) 进行评估。")
    
#     test_files = sorted([p for p in args.test_dir.rglob("*.yaml") if p.is_file()])
#     logger.info(f"将在测试集 {args.test_dir} 的 {len(test_files)} 个指纹文件上进行评估。")

#     Reasoner = reasoning_module.Reasoner
#     detailed_results = []; skipped = 0

#     for fpath in test_files:
#         try:
#             # 每次都用我们训练好的同一个 kb 实例
#             reasoner = Reasoner(kb) 
#             ok = safe_load_fingerprint_with_cmddir(reasoner, str(fpath), cmd_dir or str(args.microcbr_path))
#             if not ok: skipped += 1; continue
            
#             reasoner.reasoning()
#             type_scores = dict(getattr(reasoner, 'type_scores', {}) or {})
#             ranked_types = [t for t, s in sorted(type_scores.items(), key=lambda x: x[1], reverse=True)]
            
#             parsed = load_yaml_or_json(fpath)
#             true_label = get_true_label(parsed)

#             detailed_results.append({
#                 'file': os.path.basename(fpath),
#                 'true_label': true_label,
#                 'ranked_types': ranked_types,
#                 'top1_guess': ranked_types[0] if ranked_types else None,
#                 'top1_correct': (true_label == ranked_types[0]) if ranked_types and true_label else False,
#             })
#         except Exception as e:
#             logger.exception(f"处理文件时异常，跳过: {fpath} -> {e}"); skipped += 1; continue
            
#     logger.info(f"--- 评估阶段结束 ---\n")

#     # --- 结果报告 (与 V2.2 逻辑相同) ---
#     max_k = min(10, len(kb_types))
#     topk_stats, mrr, total = compute_topk_stats(detailed_results, kb_types, max_k=max_k)

#     with open(args.out_dir / "diagnostics_detailed.yaml", 'w', encoding='utf-8') as f:
#         yaml.dump({'meta': {'total_files': len(test_files), 'skipped': skipped, 'evaluated': total}, 'results': detailed_results}, f, default_flow_style=False)
#     with open(args.out_dir / "accuracy_report.csv", 'w', newline='', encoding='utf-8') as cf:
#         writer = csv.writer(cf); writer.writerow(['k', 'accuracy']);
#         for k, acc in sorted(topk_stats.items()): writer.writerow([k, f"{acc:.4f}"])

#     logger.info("="*80)
#     logger.info(f"评估完成！结果已保存至: {args.out_dir.resolve()}")
#     logger.info(f"总计: {len(test_files)} | 已评估: {total} | 已跳过: {skipped}")
#     logger.info(f"MRR (Mean Reciprocal Rank): {mrr:.4f}")
#     print("--- Top-K Accuracy ---")
#     for k, acc in sorted(topk_stats.items()):
#         print(f"  Top-{k:<2}: {acc:.2%}")
#     logger.info("="*80)
#     return 0

# if __name__ == "__main__":
#     sys.exit(main())
