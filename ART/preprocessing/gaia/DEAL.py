import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ART_ROOT = os.path.dirname(os.path.dirname(_HERE))
DATA_DIR = os.path.join(ART_ROOT, "src", "data")
CLASSIFIED_DIR = os.environ.get("ART_CLASSIFIED_DIR", os.path.join(ART_ROOT, "classified_data"))
RAW_DIR = os.environ.get("ART_RAW_DIR", os.path.join(ART_ROOT, "raw_data"))

import os
from multiprocessing.util import is_exiting

import yaml
import pandas as pd

config_path = os.path.join(ART_ROOT, 'preprocessing', 'config.yaml')
config = yaml.load(open(config_path, 'r'), Loader=yaml.FullLoader)

base_path = config['path']['dir_path']
if not os.path.isabs(base_path):
    base_path = os.path.join(ART_ROOT, base_path)

dimension = config['path']['dimension']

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
save_path = config['path']['save_dir_path']
if not os.path.isabs(save_path):
    save_path = os.path.join(ART_ROOT, save_path)

dimension_dict = {'log':'service','metric':'cmdb_id','trace':'service_name'}

count = 0
for union in file_paths_list:
    file_path = union[0]
    date = union[1]
    df = pd.read_csv(file_path)

    col_name = dimension_dict[dimension]

    # grouped_data_df = df.groupby('service')

    # grouped_data_df = df.groupby('cmdb_id')

    # grouped_data_df = df.groupby('service_name')

    grouped_data_df = df.groupby(col_name)
    for key, data in grouped_data_df:
        cmdb_id = key
        cmdb_id = cmdb_id.split('.')[-1]
        saved_path = os.path.join(save_path, f'{cmdb_id}',f'{date}')
        is_Exited = os.path.exists(saved_path)
        if not is_Exited:
            os.makedirs(saved_path)

        saved_path = os.path.join(saved_path, f'{dimension}.csv')
        is_Exited = os.path.exists(saved_path)
        data.to_csv(saved_path, index=False, mode='a', header=not is_Exited)
        print(f'已处理{saved_path}')
    count += 1
    print(f'已处理{count}/{len(file_paths_list)}')