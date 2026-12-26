from src.pattern_ranker import *
import argparse
import os
from drain3.template_miner_config import TemplateMinerConfig
from drain3.file_persistence import FilePersistence
from drain3.template_miner import TemplateMiner
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


log_dir = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(log_dir, exist_ok=True)

# 日志文件路径，例如 logs/2025-09-03_nezha.log
log_path = os.path.join(
    log_dir, f"{datetime.datetime.now():%Y-%m-%d}_nezha.log"
)

# 初始化 logger
logger = Logger(log_path, logging.DEBUG, __name__).getlog()

def get_miner(ns: str):
    # 配置与持久化文件都放在项目内的 log_template 目录
    cfg_path = os.path.join(BASE_DIR, "log_template", f"drain3_{ns}.ini")
    bin_path = os.path.join(BASE_DIR, "log_template", f"{ns}.bin")

    # 目录确保存在（尤其是首次运行时 .bin 不在）
    os.makedirs(os.path.dirname(cfg_path), exist_ok=True)

    if not os.path.isfile(cfg_path):
        logger.error("Drain3 配置不存在：%s", cfg_path)
        # 可选择 raise 或回退：raise FileNotFoundError(cfg_path)

    config = TemplateMinerConfig()
    config.load(cfg_path)
    config.profiling_enabled = False

    persistence = FilePersistence(bin_path)
    return TemplateMiner(persistence, config=config)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Nezha')

    parser.add_argument('--ns', default="hipster", help='namespace')
    parser.add_argument('--level', default="service", help='service-level or inner-service level')

    args = parser.parse_args()
    ns = args.ns
    level = args.level



    if ns == "ts":
        normal_time1 = "2023-01-29 08:50"
        path1 = os.path.join(BASE_DIR, "rca_data", "2023-01-29", "2023-01-29-fault_list.json")

        normal_time2 = "2023-01-30 11:39"
        path2 = os.path.join(BASE_DIR, "rca_data", "2023-01-30", "2023-01-30-fault_list.json")

        log_template_miner = get_miner(ns)
        inject_list = [path1]
        normal_time_list = [normal_time1]

        if level=="service":
            logger.info("------- Trainticket Result at service level -------")
            evaluation_pod(normal_time_list, inject_list, ns,log_template_miner)
        else:
            logger.info("------- Trainticket Result at inner service level -------")
            evaluation(normal_time_list, inject_list, ns,log_template_miner)

    else:
        logger.info("Unknown namespace")
