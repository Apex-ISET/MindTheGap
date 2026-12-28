# """
# 知识库（Knowledge Base）管理模块 (重构优化版)

# 功能:
# - 加载、校验并预处理 MicroCBR 的知识库 YAML 文件。
# - 提供极其详细的 Schema 校验错误报告，精确定位问题。
# - 计算知识库中各类指纹特征的权重分数。
# - 修复了原始代码中的 bug 并提升了代码质量。
# """

# import yaml
# import os
# import logging
# from typing import Union, Dict, Any, List, Tuple

# # 假设 weight.py 和 schema.py 在同一目录下或 Python 路径中
# from weight import Weight
# from schema import Schema, SchemaError, Optional

# # --- 日志配置 ---
# # 使用 __name__ 获取当前模块的 logger，这是标准实践
# logging.basicConfig(
#     level=logging.INFO,
#     format='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s'
# )
# _LOGGER = logging.getLogger(__name__)


# class KB:
#     """
#     管理知识库的加载、校验和特征评分。
#     """
#     def __init__(self) -> None:
#         self.kb: Dict[str, Any] = {}
        
#         # 实例级别的指纹列表 (每个元素是一个案例的指纹列表)
#         self.metrics: List[List[str]] = []
#         self.traces: List[List[str]] = []
#         self.logs: List[List[str]] = []
#         self.cmds: List[List[str]] = []

#         # 故障类型级别的指纹列表 (每个元素是一个故障类型的所有案例的指纹列表)
#         self.type_metrics: List[List[str]] = []
#         self.type_traces: List[List[str]] = []
#         self.type_logs: List[List[str]] = []
#         self.type_cmds: List[List[str]] = []

#         # 最终计算出的权重分数
#         self.metrics_score: Dict[str, float] = {}
#         self.traces_score: Dict[str, float] = {}
#         self.logs_score: Dict[str, float] = {}
#         self.cmds_score: Dict[str, float] = {}
#         self.type_metrics_score: Dict[str, float] = {}
#         self.type_traces_score: Dict[str, float] = {}
#         self.type_logs_score: Dict[str, float] = {}
#         self.type_cmds_score: Dict[str, float] = {}
        
#         # 定义知识库的 Schema，便于复用
#         self._schema = self._build_schema()

#     def _build_schema(self) -> Schema:
#         """构建并返回知识库所需的 Schema 对象。"""
#         anomaly_schema = [{"index": int, "action": str, Optional("order"): int}]
        
#         # 使用字典推导式简化定义
#         metric_types = ["network", "cpu", "memory", "io", "container", "mongo", 
#                         "mysql", "icmp", "time", "jvm", "http"]
#         custom_metrics_schema = {Optional(m_type): anomaly_schema for m_type in metric_types}

#         custom_traces_schema = {Optional("onehop"): anomaly_schema}
#         custom_logs_schema = {Optional("pod"): anomaly_schema}
#         custom_cmds_schema = {Optional("config"): anomaly_schema, Optional("exec"): anomaly_schema}

#         case_schema = [{
#             "index": int,
#             "experiment": str,
#             "instance_related": bool,
#             Optional("order"): bool,
#             "anomalies": {
#                 Optional("metrics"): custom_metrics_schema,
#                 Optional("traces"): custom_traces_schema,
#                 Optional("logs"): custom_logs_schema,
#                 Optional("cmds"): custom_cmds_schema,
#             },
#         }]

#         fault_types = ["network", "pod", "stress", "time", "jvm", "dns", "http", "io", "config"]
#         config_schema_def = {Optional(f_type): case_schema for f_type in fault_types}

#         return Schema(config_schema_def)

#     def load(self, kb_source: Union[str, dict]) -> Dict[str, Any]:
#         """
#         加载并处理知识库。

#         Args:
#             kb_source (Union[str, dict]): 知识库的文件路径或已加载的字典。

#         Raises:
#             FileNotFoundError: 如果提供的路径文件不存在。
#             ValueError: 如果知识库校验失败，会包含详细的错误信息。
#             Exception: 其他加载或处理过程中的未知错误。

#         Returns:
#             dict: 加载并验证通过的知识库。
#         """
#         _LOGGER.info(f"开始加载知识库...")

#         try:
#             if isinstance(kb_source, str):
#                 _LOGGER.info(f"从文件加载: {kb_source}")
#                 if not os.path.exists(kb_source):
#                     raise FileNotFoundError(f"知识库文件未找到: {kb_source}")
#                 with open(kb_source, 'r', encoding='utf-8') as f:
#                     self.kb = yaml.safe_load(f)
#             elif isinstance(kb_source, dict):
#                 _LOGGER.info("从已有的字典对象加载。")
#                 self.kb = kb_source
#             else:
#                 raise TypeError(f"不支持的知识库源类型: {type(kb_source)}")

#             if not self.kb:
#                 raise ValueError("知识库文件为空或内容无效。")

#             # --- 核心改进：调用带有详细错误报告的校验方法 ---
#             self._check_kb_with_detailed_report()
            
#             _LOGGER.info("知识库加载并校验成功，开始计算特征权重...")
#             self._score_fingerprint()
#             _LOGGER.info("特征权重计算完成。")
            
#             return self.kb
            
#         except (FileNotFoundError, ValueError, TypeError) as e:
#             _LOGGER.error(f"知识库加载失败: {e}")
#             raise  # 直接将带有清晰信息的异常向上抛出
#         except Exception as e:
#             _LOGGER.error(f"加载知识库时发生未知错误: {e}")
#             # 对于原始代码的 Exception，我们保留它，但现在它只在最意外的情况下触发
#             raise Exception("加载知识库时发生未知错误。") from e

#     def _check_kb_with_detailed_report(self) -> None:
#         """
#         使用 schema.validate 并提供极其详细的错误定位。
#         这是对原始 check_kb 的核心改进。
#         """
#         try:
#             self._schema.validate(self.kb)
#             _LOGGER.info("知识库 Schema 结构校验通过。")
#         except SchemaError as e:
#             # --- 错误报告增强 ---
#             # SchemaError 的 e.autos 属性通常能给出不错的错误提示
#             # 我们将其包装成更易读的格式
#             error_path = " -> ".join(map(str, e.path)) if e.path else "顶层结构"
#             error_msg = (
#                 f"知识库 Schema 校验失败！\n"
#                 f"========================= Schema Error =========================\n"
#                 f"错误路径: {error_path}\n"
#                 f"错误详情: {e.args[0]}\n"
#                 f"问题数据 (部分): {str(e.error)[:200]}...\n"
#                 f"================================================================"
#             )
#             # 抛出一个新的、信息更丰富的 ValueError
#             raise ValueError(error_msg) from e
#         except Exception as e:
#             _LOGGER.error(f"在 Schema 校验期间发生未知错误: {e}")
#             raise

#     def _score_fingerprint(self) -> None:
#         """遍历知识库，提取指纹并计算权重分数。"""
#         if not self.kb:
#             _LOGGER.warning("知识库为空，无法进行特征评分。")
#             return

#         for chaos_type, cases in self.kb.items():
#             type_metrics, type_traces, type_logs, type_cmds = [], [], [], []
            
#             for case in cases:
#                 anomalies = case.get("anomalies", {})
                
#                 # 使用 .get() 避免因缺少 key 而报错
#                 metrics = anomalies.get("metrics")
#                 traces = anomalies.get("traces")
#                 logs = anomalies.get("logs")
#                 cmds = anomalies.get("cmds")

#                 # 分析单个案例的指纹
#                 metrics_instance, traces_instance, logs_instance, cmds_instance = self._analyse_case(
#                     metrics, traces, logs, cmds
#                 )

#                 # 累加到故障类型的指纹列表中
#                 type_metrics.extend(metrics_instance)
#                 type_traces.extend(traces_instance)
#                 type_logs.extend(logs_instance)
#                 type_cmds.extend(cmds_instance)

#             # 将整个故障类型的指纹集合添加到总列表中
#             if type_metrics: self.type_metrics.append(type_metrics)
#             if type_traces: self.type_traces.append(type_traces)
#             if type_logs: self.type_logs.append(type_logs)
#             if type_cmds: self.type_cmds.append(type_cmds)

#         # 批量计算所有类别的权重
#         data_to_score = {
#             "metrics_score": self.metrics, "traces_score": self.traces,
#             "logs_score": self.logs, "cmds_score": self.cmds,
#             "type_metrics_score": self.type_metrics, "type_traces_score": self.type_traces,
#             "type_logs_score": self.type_logs, "type_cmds_score": self.type_cmds,
#         }

#         for score_attr, data in data_to_score.items():
#             if not data: continue
            
#             weight = Weight(data)
#             weighted_score = weight()
            
#             # 归一化处理
#             max_score = max(weighted_score.values()) if weighted_score else 0
#             if max_score > 0:
#                 for key in weighted_score:
#                     weighted_score[key] /= max_score
            
#             setattr(self, score_attr, weighted_score)

#     def _analyse_case(
#         self, metrics: Dict, traces: Dict, logs: Dict, cmds: Dict
#     ) -> Tuple[List[str], List[str], List[str], List[str]]:
#         """分析单个案例中的所有指纹类别。"""
        
#         metrics_instance = self._flatten_fingerprint(metrics, "metrics")
#         traces_instance = self._flatten_fingerprint(traces, "traces")
#         logs_instance = self._flatten_fingerprint(logs, "logs")
#         cmds_instance = self._flatten_fingerprint(cmds, "cmds")

#         # 将压平后的指纹添加到实例级别的总列表中
#         if metrics_instance: self.metrics.append(metrics_instance)
#         if traces_instance: self.traces.append(traces_instance)
#         if logs_instance: self.logs.append(logs_instance)
#         if cmds_instance: self.cmds.append(cmds_instance)
        
#         return metrics_instance, traces_instance, logs_instance, cmds_instance

#     def _flatten_fingerprint(
#         self, fingerprint: Dict, category: str
#     ) -> List[str]:
#         """
#         将结构化的指纹字典“压平”成一个唯一的字符串列表。
#         例如：{'cpu': [{'index': 0, 'action': 'spikes'}]} -> ['cpu-0-spikes']
#         """
#         if not fingerprint:
#             return []

#         flattened_list = []
#         for sub_category, clues in fingerprint.items():
#             for clue in clues:
#                 # 构造唯一的特征名称
#                 clue_name = f"{sub_category}-{clue['index']}-{clue['action']}"
#                 flattened_list.append(clue_name)

#         return flattened_list

# class KB_Chaos:
#     def __init__(self, chaos_path):
#         self.chaos_path = chaos_path
#         self.last_chaos = None

#     def is_instance_related(self):
#         """Check whether chaos is instance related"""

#         if len(os.listdir(self.chaos_path)) == 0:
#             _LOGGER.error("No chaos found in {}".format(self.chaos_path))
#             return True, None

#         for chaos in os.listdir(self.chaos_path):
#             if chaos.endswith(".yaml"):
#                 f = open(self.chaos_path + "/" + chaos)
#                 data = f.read()
#                 f.close()
#                 data = yaml.safe_load(data)
#                 if self.last_chaos is None:
#                     self.last_chaos = data

#                 else:
#                     if data["anomalies"] == self.last_chaos["anomalies"]:
#                         continue
#                     else:
#                         return True, data

#         if len(os.listdir(self.chaos_path)) <= 2:
#             return True, data

#         return False, data
#!/usr/bin/env python3
"""
知识库（Knowledge Base）管理模块 (Holistically Improved Version)

功能:
- 加载、校验并预处理 MicroCBR 的知识库 YAML 文件。
- 提供极其详细的 Schema 校验错误报告，精确定位问题。
- 计算知识库中各类指纹特征的权重分数。
- 修复了原始代码中的 bug 并提升了代码质量与健壮性。
"""
import yaml
import os
import logging
from pathlib import Path
from typing import Union, Dict, Any, List, Tuple, Optional as TypingOptional

# 假设 weight.py 和 schema.py 在同一目录下或 Python 路径中
from weight import Weight
from schema import Schema, SchemaError, Optional

# --- 日志配置 ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - [%(levelname)s] - %(message)s'
)
_LOGGER = logging.getLogger(__name__)


class KB:
    """
    管理知识库的加载、校验和特征评分。
    """
    def __init__(self) -> None:
        self.kb: Dict[str, Any] = {}
        
        # 指纹列表，用于权重计算
        self.metrics: List[List[str]] = []
        self.traces: List[List[str]] = []
        self.logs: List[List[str]] = []
        self.cmds: List[List[str]] = []

        self.type_metrics: List[List[str]] = []
        self.type_traces: List[List[str]] = []
        self.type_logs: List[List[str]] = []
        self.type_cmds: List[List[str]] = []

        # 最终计算出的权重分数
        self.metrics_score: Dict[str, float] = {}
        self.traces_score: Dict[str, float] = {}
        self.logs_score: Dict[str, float] = {}
        self.cmds_score: Dict[str, float] = {}
        self.type_metrics_score: Dict[str, float] = {}
        self.type_traces_score: Dict[str, float] = {}
        self.type_logs_score: Dict[str, float] = {}
        self.type_cmds_score: Dict[str, float] = {}
        
        # 在初始化时构建一次 Schema，提高效率
        self._schema = self._build_schema()

    def _build_schema(self) -> Schema:
        """构建并返回知识库所需的 Schema 对象。"""
        anomaly_schema = [{"index": int, "action": str, Optional("order"): int}]
        
        metric_types = ["network", "cpu", "memory", "io", "container", "mongo", 
                        "mysql", "icmp", "time", "jvm", "http"]
        custom_metrics_schema = {Optional(m_type): anomaly_schema for m_type in metric_types}

        custom_traces_schema = {Optional("onehop"): anomaly_schema}
        custom_logs_schema = {Optional("pod"): anomaly_schema}
        custom_cmds_schema = {Optional("config"): anomaly_schema, Optional("exec"): anomaly_schema}

        case_schema = [{
            "index": int,
            "experiment": str,
            "instance_related": bool,
            Optional("order"): bool,
            "anomalies": {
                Optional("metrics"): custom_metrics_schema,
                Optional("traces"): custom_traces_schema,
                Optional("logs"): custom_logs_schema,
                Optional("cmds"): custom_cmds_schema,
            },
        }]

        fault_types = ["network", "pod", "stress", "time", "jvm", "dns", "http", "io", "config"]
        config_schema_def = {Optional(f_type): case_schema for f_type in fault_types}

        return Schema(config_schema_def)

    def load(self, kb_source: Union[str, dict, Path]) -> Dict[str, Any]:
        """
        加载并处理知识库。

        Args:
            kb_source: 知识库的文件路径 (str 或 Path 对象) 或已加载的字典。

        Raises:
            FileNotFoundError: 如果提供的路径文件不存在。
            ValueError: 如果知识库校验失败或文件为空。
            TypeError: 如果输入源类型不被支持。
        """
        _LOGGER.info("开始加载知识库...")
        try:
            if isinstance(kb_source, (str, Path)):
                kb_path = Path(kb_source)
                _LOGGER.info(f"从文件加载: {kb_path}")
                if not kb_path.exists():
                    raise FileNotFoundError(f"知识库文件未找到: {kb_path}")
                with open(kb_path, 'r', encoding='utf-8') as f:
                    self.kb = yaml.safe_load(f)
            elif isinstance(kb_source, dict):
                _LOGGER.info("从已有的字典对象加载。")
                self.kb = kb_source
            else:
                raise TypeError(f"不支持的知识库源类型: {type(kb_source)}")

            if not self.kb:
                raise ValueError("知识库文件为空或内容无效。")

            self._check_kb_with_detailed_report()
            
            _LOGGER.info("知识库加载并校验成功，开始计算特征权重...")
            self._score_fingerprint()
            _LOGGER.info("特征权重计算完成。")
            
            return self.kb
            
        except (FileNotFoundError, ValueError, TypeError, SchemaError) as e:
            _LOGGER.error(f"知识库加载失败: {e}")
            raise
        except Exception as e:
            _LOGGER.error(f"加载知识库时发生未知错误: {e}")
            raise Exception("加载知识库时发生未知错误。") from e

    def _check_kb_with_detailed_report(self) -> None:
        """使用 schema.validate 并提供极其详细的错误定位。"""
        try:
            self._schema.validate(self.kb)
            _LOGGER.info("知识库 Schema 结构校验通过。")
        except SchemaError as e:
            error_path = " -> ".join(map(str, e.path)) if e.path else "顶层结构"
            error_msg = (
                f"知识库 Schema 校验失败！\n"
                f"========================= Schema Error =========================\n"
                f"错误路径: {error_path}\n"
                f"错误详情: {e.args[0]}\n"
                f"问题数据 (部分): {str(e.error)[:200]}...\n"
                f"================================================================"
            )
            raise ValueError(error_msg) from e

    def _score_fingerprint(self) -> None:
        """遍历知识库，提取指纹并计算权重分数。"""
        if not self.kb:
            _LOGGER.warning("知识库为空，无法进行特征评分。")
            return

        for chaos_type, cases in self.kb.items():
            type_metrics, type_traces, type_logs, type_cmds = [], [], [], []
            
            for case in cases:
                anomalies = case.get("anomalies", {})
                
                metrics_instance, traces_instance, logs_instance, cmds_instance = self._analyse_case(anomalies)

                type_metrics.extend(metrics_instance)
                type_traces.extend(traces_instance)
                type_logs.extend(logs_instance)
                type_cmds.extend(cmds_instance)

            if type_metrics: self.type_metrics.append(type_metrics)
            if type_traces: self.type_traces.append(type_traces)
            if type_logs: self.type_logs.append(type_logs)
            if type_cmds: self.type_cmds.append(type_cmds)

        data_to_score = {
            "metrics_score": self.metrics, "traces_score": self.traces,
            "logs_score": self.logs, "cmds_score": self.cmds,
            "type_metrics_score": self.type_metrics, "type_traces_score": self.type_traces,
            "type_logs_score": self.type_logs, "type_cmds_score": self.type_cmds,
        }

        for score_attr, data in data_to_score.items():
            if not data: continue
            
            weight = Weight(data)
            weighted_score = weight()
            
            max_score = max(weighted_score.values()) if weighted_score else 0
            if max_score > 0:
                normalized_score = {k: v / max_score for k, v in weighted_score.items()}
                setattr(self, score_attr, normalized_score)

    def _analyse_case(self, anomalies: Dict) -> Tuple[List[str], List[str], List[str], List[str]]:
        """分析单个案例中的所有指纹类别。"""
        metrics_instance = self._flatten_fingerprint(anomalies.get("metrics"))
        traces_instance = self._flatten_fingerprint(anomalies.get("traces"))
        logs_instance = self._flatten_fingerprint(anomalies.get("logs"))
        cmds_instance = self._flatten_fingerprint(anomalies.get("cmds"))

        if metrics_instance: self.metrics.append(metrics_instance)
        if traces_instance: self.traces.append(traces_instance)
        if logs_instance: self.logs.append(logs_instance)
        if cmds_instance: self.cmds.append(cmds_instance)
        
        return metrics_instance, traces_instance, logs_instance, cmds_instance

    def _flatten_fingerprint(self, fingerprint: TypingOptional[Dict]) -> List[str]:
        """将结构化的指纹字典“压平”成一个唯一的字符串列表。"""
        if not fingerprint:
            return []

        flattened_list = []
        for sub_category, clues in fingerprint.items():
            for clue in clues:
                clue_name = f"{sub_category}-{clue['index']}-{clue['action']}"
                flattened_list.append(clue_name)

        return flattened_list


class KB_Chaos:
    """
    一个辅助类，用于检查混沌工程实验文件是否与实例相关。
    """
    def __init__(self, chaos_path: Union[str, Path]):
        self.chaos_path = Path(chaos_path)
        self.last_chaos: TypingOptional[Dict] = None

    def is_instance_related(self) -> Tuple[bool, TypingOptional[Dict]]:
        """
        检查目录中的混沌实验配置，判断它们的异常指纹是否都相同。
        如果存在任何差异，则认为实验是“实例相关的”。
        """
        if not self.chaos_path.is_dir():
            _LOGGER.error(f"混沌实验目录不存在: {self.chaos_path}")
            return True, None

        chaos_files = sorted(self.chaos_path.glob('*.yaml'))
        if not chaos_files:
            _LOGGER.warning(f"在 {self.chaos_path} 中未找到任何 .yaml 文件")
            return True, None

        latest_data = None
        for chaos_file in chaos_files:
            try:
                with open(chaos_file, 'r', encoding='utf-8') as f:
                    data = yaml.safe_load(f)
                    latest_data = data  # 总是记录最后成功读取的数据
                
                if self.last_chaos is None:
                    self.last_chaos = data
                elif data.get("anomalies") != self.last_chaos.get("anomalies"):
                    # 只要发现一个指纹不同，就立即返回 True
                    return True, data
            except (IOError, yaml.YAMLError) as e:
                _LOGGER.error(f"读取或解析混沌文件失败 {chaos_file}: {e}")
                continue # 跳过损坏的文件

        # 如果遍历完所有文件，指纹都相同
        # 原始逻辑：如果文件数<=2，也算相关。我们保留这个逻辑。
        if len(chaos_files) <= 2:
            return True, latest_data

        return False, latest_data