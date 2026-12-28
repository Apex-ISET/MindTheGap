import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ART_ROOT = os.path.dirname(os.path.dirname(_HERE))
DATA_DIR = os.path.join(ART_ROOT, "src", "data")
CLASSIFIED_DIR = os.environ.get("ART_CLASSIFIED_DIR", os.path.join(ART_ROOT, "classified_data"))
RAW_DIR = os.environ.get("ART_RAW_DIR", os.path.join(ART_ROOT, "raw_data"))

import os
from datetime import datetime
from tqdm import tqdm

import pandas as pd
import numpy as np

def __add_by_date__(files, dates):
    r"""
    :files 一堆含有时间信息的文件列表
    :dates 日期
    :return 返回一个按dates排的二维列表
    """
    _files = [[] for _ in dates]
    for index, date in enumerate(dates):
        for file in files:
            if file.find(date) != -1:
                _files[index].append(file)
    return _files


dates =  [
            "2021-07-04",
            "2021-07-05",
            "2021-07-06",
            "2021-07-07",
            "2021-07-08",
            "2021-07-09",
            "2021-07-10",
            "2021-07-11",
            "2021-07-12",
            "2021-07-13",
            "2021-07-14",
            "2021-07-15",
            "2021-07-16",
            "2021-07-17",
            "2021-07-18",
            "2021-07-20",
            "2021-07-21",
            "2021-07-22",
            "2021-07-23",
            "2021-07-24",
            "2021-07-25",
            "2021-07-26",
            "2021-07-27",
            "2021-07-28",
            "2021-07-29",
            "2021-07-30",
            "2021-07-31",
        ]

dataset_path = os.path.join(RAW_DIR, "new_GAIA")
save_dir = os.path.join(CLASSIFIED_DIR, "gaia")

dir_list = []
with os.scandir(dataset_path) as entries:
    for entry in entries:
        if entry.is_dir():
            dir_list.append(os.path.join(dataset_path,entry.name))


_dirs = __add_by_date__(dir_list, dates)
_files = [[] for _ in _dirs]
max = np.zeros(len(_dirs))
min = np.zeros(len(_dirs))
min += 162593280000
for index, dirs in enumerate(_dirs):
    for dir in dirs:
        if not os.path.isdir(dir):
            continue
        for dirpath, _, filenames in os.walk(dir):
            for filename in filenames:
                _files[index].append(os.path.join(dirpath, filename))

for index, files in enumerate(_files):
    for file in files:
        df = pd.read_csv(file)
        if file.find('groundtruth') != -1:
            df["timestamp"] = df["st_time"].apply(
                lambda x: datetime.strptime(
                    x.split(".")[0], "%Y-%m-%d %H:%M:%S"
                ).timestamp()
            )
        cur_max= df["timestamp"].max()
        cur_min= df["timestamp"].min()
        if cur_max > max[index]:
            max[index] = cur_max
        if cur_min< min[index]:
            min[index] = cur_min

print(max)
print(min)

extend_timestamp = np.empty(len(max),dtype=object)
for index in range(len(max)):
    _max = max[index]
    _min = min[index]
    # 当天没有任何数据
    if _max == 0:
        extend_timestamp[index] =  None
        continue

    extend_timestamp[index] = np.arange(_min, _max, 60)


for index in range(len(extend_timestamp)):
    # , index, date, service, instance, message, level, anomaly_type, st_time, ed_time, duration, data_type
    new_data = {"date":[],"service":[],"instance":[],"message":[],"level":[],"anomaly_type":[],"st_time":[],"ed_time":[],"duration":[],"data_type":[]}
    # new_data = pd.DataFrame(columns=["","index","service","instance","message","anomaly_type","st_time","ed_time","duration","data_type"])

    if extend_timestamp[index] is None:
        continue

    for _index in tqdm(range(len(extend_timestamp[index]))):
        timestamp = extend_timestamp[index][_index]

        date_obj = datetime.fromtimestamp(timestamp)
        date = date_obj.strftime("%Y-%m-%d %H:%M:%S")
        time_date_obj = datetime.fromtimestamp(timestamp+60)
        time_date = time_date_obj.strftime("%Y-%m-%d %H:%M:%S")
        new_data["level"].append("INFO")
        new_data["date"].append(date)
        new_data["service"].append("dbservice")
        new_data["instance"].append("dbservice2")
        new_data["message"].append(f"{date} | [memory_anomalies]")
        new_data["anomaly_type"].append("[memory_anomalies]")
        new_data["st_time"].append(date)
        new_data["ed_time"].append(time_date)
        new_data["duration"].append(60)
        new_data["data_type"].append("train")
    new_df = pd.DataFrame(new_data)
    for dir in os.listdir(save_dir):
        if not os.path.isdir(os.path.join(save_dir, dir)):
            continue
        __dir = os.path.join(save_dir, dir, f"{dates[index]}")
        if not os.path.exists(__dir):
            os.makedirs(__dir)
        __path = os.path.join(save_dir,dir,f"{dates[index]}","groundtruth.csv")
        if os.path.exists(__path):
            os.remove(__path)
        new_df.to_csv(os.path.join(save_dir,dir,f"{dates[index]}","groundtruth.csv"))

# def ts_to_date(timestamp):
#     dt = datetime.fromtimestamp(timestamp)
#     formatted_time = dt.strftime("%Y-%m-%d %H:%M:%S")
#     return formatted_time

