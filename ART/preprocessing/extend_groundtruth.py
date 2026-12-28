import os
from datetime import datetime
import re
import pandas as pd
import numpy as np

# def get_date_list(path:str):
#     date_list = []
#     for date in os.listdir(path):
#         if not re.match(r'\d{4}-\d{2}-\d{2}', date):
#             raise ValueError("file name not match")
#         date_list.append(date)
#     return date_list


def extend_groundtruth(dataset_dir, save_dir, default_columns_value:dict, dates):

    # print(default_columns_value)

    # dates = get_date_list(dataset_dir)

    dir_list = [os.path.join(dataset_dir, date) for date in dates]

    max = np.zeros(len(dates))
    min = np.zeros(len(dates))
    min += 162593280000

    file_list = [[] for _ in dates]
    for index,dir in enumerate(dir_list):
        for root, dirs, files in os.walk(dir):
            for file in files:
                if file.endswith('.csv'):
                    file_list[index].append(os.path.join(root, file))

    print(file_list)

    for index, files in enumerate(file_list):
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
                max[index] = cur_max - 60
            if cur_min< min[index]:
                min[index] = cur_min + 60

    # for index in range(1,len(max)):
    #     if min[index] <= max[index-1]:
    #         min[index] = max[index-1] + 60
    #
    # print(max)
    # print(min)

    extend_timestamp = np.empty(len(dates),dtype=object)
    for index in range(len(max)):
        _max = max[index]
        _min = min[index]
        # 当天没有任何数据
        if not _max >  0:
            extend_timestamp[index] =  None
            print(f"{dates[index]}不存在数据")
            continue

        extend_timestamp[index] = np.arange(_min, _max, 60)


    columns = ["st_time", "ed_time", "duration", "anomaly_type", "instance"]
    for index in range(len(extend_timestamp)):

        new_data = {column_name:[] for column_name in columns}

        if extend_timestamp[index] is None:
            continue

        for _index in range(len(extend_timestamp[index])):
            timestamp = extend_timestamp[index][_index]
            date_obj = datetime.fromtimestamp(timestamp)
            date = date_obj.strftime("%Y-%m-%d %H:%M:%S")
            time_date_obj = datetime.fromtimestamp(timestamp+60)
            time_date = time_date_obj.strftime("%Y-%m-%d %H:%M:%S")
            new_data["st_time"].append(date)
            new_data["ed_time"].append(time_date)
            new_data["duration"].append(60)
            new_data["anomaly_type"].append(default_columns_value["anomaly_type"])
            new_data["instance"].append(default_columns_value["instance"])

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



