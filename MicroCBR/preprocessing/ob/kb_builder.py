#!/usr/bin/env python3
# --- START OF FILE: kb_builder.py ---

"""
MicroCBR 知识库自动生成器 (V1.0)

功能:
- 自动扫描一个包含多个指纹 YAML 文件的目录。
- 根据预定义的映射规则，将指纹按高级类别（stress, network, pod 等）进行聚合。
- 统计每个类别下各种异常特征（metrics, logs, traces）的出现频率。
- 根据频率阈值筛选出每个类别的核心、高频特征。
- 生成一个浓缩、提炼过的新版 KNOWLEDGE_BASE.yaml 文件，可直接用于推理。

使用方法:
  python3 kb_builder.py --input ./path/to/fingerprints/ --output KNOWLEDGE_BASE_NEW.yaml
"""

import argparse
import logging
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any

import yaml
from tqdm import tqdm

# --- 配置 ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s')
logger = logging.getLogger(Path(__file__).stem)

# [核心配置 1] 定义 groundtruth 标签到高级类别的映射
GROUNDTRUTH_TO_CATEGORY: Dict[str, str] = {
    'cpu_consumed': 'stress',
    'cpu_contention': 'stress',
    'network_delay': 'network',
    'exception': 'pod',
    'return': 'pod',
}

# [核心配置 2] 特征频率阈值
# 只有在一个类别中，出现频率超过这个值的特征才会被保留在最终的知识库中。
# 例如，0.25 意味着一个特征至少要在该类别的 25% 的案例中都出现过。
FEATURE_FREQUENCY_THRESHOLD = 0.10

class KnowledgeBaseBuilder:
    """从指纹文件目录自动构建和提炼知识库。"""

    def __init__(self, category_mapping: Dict[str, str], threshold: float):
        self.category_mapping = category_mapping
        self.threshold = threshold
        # 用于存储聚合数据的结构: {category: {total_cases: int, features: {feature_str: count}}}
        self.aggregated_data: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"total_cases": 0, "features": defaultdict(int)}
        )

    def _fingerprint_to_feature_set(self, data: Dict) -> set:
        """将指纹中的 anomalies 结构扁平化为一组唯一的特征字符串。"""
        feature_set = set()
        if 'anomalies' not in data:
            return feature_set

        for mode, categories in data['anomalies'].items():
            for category, anomalies in categories.items():
                for anomaly in anomalies:
                    # 创建一个唯一的、可哈希的特征表示，例如: "metrics.cpu.index:7.action:spikes"
                    feature_str = f"{mode}.{category}.index:{anomaly['index']}.action:{anomaly['action']}"
                    feature_set.add(feature_str)
        return feature_set

    def aggregate_fingerprints(self, input_dir: Path):
        """遍历输入目录，加载所有指纹，并聚合特征。"""
        logger.info(f"开始从目录 {input_dir} 聚合指纹...")
        fingerprint_files = list(input_dir.glob('*.yaml'))
        if not fingerprint_files:
            logger.error("输入目录中未找到任何 .yaml 指纹文件。")
            return

        for f in tqdm(fingerprint_files, desc="聚合指纹文件"):
            try:
                with open(f, 'r') as yf:
                    data = yaml.safe_load(yf)
                
                groundtruth = data.get('groundtruth')
                if not groundtruth: continue

                category = self.category_mapping.get(groundtruth)
                if not category:
                    logger.debug(f"跳过 '{groundtruth}'，因为它不在类别映射中。")
                    continue
                
                # 累加该类别的案例总数
                self.aggregated_data[category]["total_cases"] += 1
                
                # 获取该指纹的所有特征，并为每个特征的计数加一
                feature_set = self._fingerprint_to_feature_set(data)
                for feature in feature_set:
                    self.aggregated_data[category]["features"][feature] += 1
            except Exception as e:
                logger.warning(f"处理文件 {f} 失败: {e}")

    def build_knowledge_base(self) -> Dict[str, List[Dict]]:
        """根据聚合数据和频率阈值，构建最终的知识库结构。"""
        logger.info(f"根据频率阈值 ({self.threshold}) 提炼核心特征...")
        new_kb = defaultdict(list)

        for category, data in self.aggregated_data.items():
            total_cases = data["total_cases"]
            if total_cases == 0: continue

            # 创建一个新的案例来代表这个类别
            representative_case = {
                "index": 0, # 每个类别只生成一个代表性案例
                "experiment": f"ob-{category}-aggregated.yaml",
                "instance_related": True,
                "anomalies": defaultdict(lambda: defaultdict(list))
            }

            # 筛选高频特征
            for feature_str, count in data["features"].items():
                frequency = count / total_cases
                if frequency >= self.threshold:
                    # 解析特征字符串，例如: "metrics.cpu.index:7.action:spikes"
                    parts = feature_str.split('.')
                    mode = parts[0]
                    cat = parts[1]
                    
                    index_part, action_part = parts[2].split(':'), parts[3].split(':')
                    index = int(index_part[1])
                    action = action_part[1]

                    # 将高频特征添加回结构化的 anomalies 中
                    representative_case["anomalies"][mode][cat].append({
                        "index": index,
                        "action": action
                    })

            # 如果这个代表性案例中包含任何异常，就将其添加到新知识库中
            if representative_case["anomalies"]:
                # [ 关 键 修 复 ]
                # 在添加之前，将 defaultdict 递归地转换为普通的 dict
                # 这样可以生成一个不含任何特殊 Python 标签的“纯净”YAML 文件
                import json
                clean_anomalies = json.loads(json.dumps(representative_case["anomalies"]))
                representative_case["anomalies"] = clean_anomalies
                
                new_kb[category].append(representative_case)

        return dict(new_kb)

    def save_knowledge_base(self, knowledge_base: Dict, output_path: Path):
        """将生成的知识库保存为 YAML 文件。"""
        logger.info(f"知识库生成完毕，保存至 {output_path}...")
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                yaml.dump(knowledge_base, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
            logger.info("保存成功！")
        except Exception as e:
            logger.error(f"保存知识库失败: {e}")

def main():
    parser = argparse.ArgumentParser(description="MicroCBR 知识库自动生成器 (V1.0)")
    parser.add_argument("-i", "--input", type=Path, required=True, help="包含YAML指纹文件的输入目录。")
    parser.add_argument("-o", "--output", type=Path, default=Path("KNOWLEDGE_BASE_NEW.yaml"), help="输出的新知识库文件名。")
    parser.add_argument("-t", "--threshold", type=float, default=FEATURE_FREQUENCY_THRESHOLD, help=f"用于筛选核心特征的频率阈值 (默认: {FEATURE_FREQUENCY_THRESHOLD})。")
    args = parser.parse_args()

    builder = KnowledgeBaseBuilder(GROUNDTRUTH_TO_CATEGORY, args.threshold)
    builder.aggregate_fingerprints(args.input)
    new_knowledge_base = builder.build_knowledge_base()
    
    if not new_knowledge_base:
        logger.warning("未能生成任何知识库案例。可能是因为没有找到足够的指纹文件，或者特征频率都低于阈值。")
        return
        
    builder.save_knowledge_base(new_knowledge_base, args.output)

if __name__ == "__main__":
    main()
# --- END OF FILE: kb_builder.py ---