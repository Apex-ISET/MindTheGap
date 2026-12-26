import os
import logging
from datetime import datetime


class Logger():
    def __init__(self, logname=None, loglevel=logging.DEBUG, loggername=None):
        """
        指定保存日志的文件路径，日志级别，以及调用文件
        将日志存入到指定的文件中
        """
        # 如果没有指定 logname，就用项目目录下的 logs 文件夹
        if logname is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            log_dir = os.path.join(base_dir, "logs")
            os.makedirs(log_dir, exist_ok=True)  # 自动建 logs 文件夹
            logname = os.path.join(log_dir, f"{datetime.now():%Y-%m-%d}_nezha.log")
        else:
            # 如果用户传了 logname，确保目录存在
            os.makedirs(os.path.dirname(logname), exist_ok=True)

        # 创建一个 logger
        self.logger = logging.getLogger(loggername)
        self.logger.setLevel(loglevel)

        # 创建一个 handler，用于写入日志文件
        fh = logging.FileHandler(logname, encoding="utf-8")
        fh.setLevel(loglevel)

        if not self.logger.handlers:
            # 再创建一个 handler，用于输出到控制台
            ch = logging.StreamHandler()
            ch.setLevel(loglevel)

            formatter = logging.Formatter(
                '[%(levelname)s]%(asctime)s %(filename)s:%(lineno)d: %(message)s'
            )
            fh.setFormatter(formatter)
            ch.setFormatter(formatter)

            self.logger.addHandler(fh)
            self.logger.addHandler(ch)

    def getlog(self):
        return self.logger
