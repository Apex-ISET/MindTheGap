import os
from multiprocessing.util import is_exiting

import yaml
import pandas as pd

dimensions = ['log', 'metric', 'trace']
dimension_dict = {'log': 'service', 'metric': 'cmdb_id', 'trace': 'service_name'}

def classify(base_path:str, save_path: str):
    for dimension in dimensions:
        file_paths_list = []
        for date_folder in os.listdir(base_path):
            date_path = os.path.join(base_path, date_folder)
            date = os.path.basename(date_path)
            if os.path.isdir(date_path):
                dimension_path=os.path.join(date_path, f'{dimension}')
                if os.path.exists(dimension_path):
                    for dimension_file in os.listdir(dimension_path):
                        if dimension_file.endswith('.csv'):
                            dimension_file = os.path.join(dimension_path, dimension_file)
                            file_paths_list.append((dimension_file, date))
        # print(file_paths_list)
        count = 0
        for union in file_paths_list:
            file_path = union[0]
            date = union[1]
            df = pd.read_csv(file_path)
            col_name = dimension_dict[dimension]
            grouped_data_df = df.groupby(col_name)
            for key, data in grouped_data_df:
                cmdb_id = key
                cmdb_id = cmdb_id.split('.')[-1]

                # tt这里对service名字特殊处理
                index = cmdb_id.find('service')
                if index != -1:
                    cmdb_id = cmdb_id[:index+7]
                index = cmdb_id.find('dashboard')
                if index != -1:
                    cmdb_id = cmdb_id[:index+9]


                saved_path = os.path.join(save_path, f'{cmdb_id}',f'{date}')
                is_Exited = os.path.exists(saved_path)
                if not is_Exited:
                    os.makedirs(saved_path)

                saved_path = os.path.join(saved_path, f'{dimension}.csv')
                is_Exited = os.path.exists(saved_path)
                data["cmdb_id"] = cmdb_id
                data.to_csv(saved_path, index=False, mode='a', header=not is_Exited)
                print(f'已处理{saved_path}')
            count += 1
            print(f'已处理{count}/{len(file_paths_list)}')

