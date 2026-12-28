import os

_HERE = os.path.dirname(os.path.abspath(__file__))
ART_ROOT = os.path.dirname(_HERE)
DATA_DIR = os.path.join(ART_ROOT, "src", "data")
CLASSIFIED_DIR = os.environ.get("ART_CLASSIFIED_DIR", os.path.join(ART_ROOT, "classified_data"))
RAW_DIR = os.environ.get("ART_RAW_DIR", os.path.join(ART_ROOT, "raw_data"))

import os

import pandas as pd


def get_files(root,key):
    __files = []
    for root, dirs, files in os.walk(root):
        for file in files:
            if file.find(key) != -1:
                __files.append(os.path.join(root, file))
    return __files


def __add_by_date__(files, dates):
    r"""
    :files 一堆含有时间信息的文件列表
    :dates 日期
    :return 返回一个按dates排的二维列表
    """
    _files = [[] for _ in dates]
    # print(_files)
    for index, date in enumerate(dates):
        for file in files:
            if file.find(date) != -1:
                _files[index].append(file)
    # print(_files)
    return _files

base_path = os.path.join(CLASSIFIED_DIR, "aiops_scene3_storage")
ex = ['cartservice', 'recommendationservice','adservice', 'currencyservice','frontend', 'productcatalogservice', 'paymentservice', 'checkoutservice', 'emailservice']
ex_dict = { name:idx for idx, name in enumerate(ex)}
instance_dir = [[] for _ in range(len(ex))]
ex_dir = [None] * len(ex)

for dir in os.listdir(base_path):
    if dir in ex:
      ex_dir[ex_dict[dir]] = (os.path.join(base_path,dir))
    else:
        for name in ex:
            if dir.find(name) != -1:
                instance_dir[ex_dict[name]].append(os.path.join(base_path,dir))

print(instance_dir)
print(ex_dir)

service_metric_path = []
dates = ['2022-05-01','2022-05-03','2022-05-05','2022-05-07','2022-05-09']
for dir in ex_dir:
    service_metric_path.append(get_files(dir,'metric'))

service_metrics_path = []
temp = []
for metric_files in service_metric_path:
     temp.append(__add_by_date__(metric_files,dates))
service_metrics_path = temp

service_metrics = [[] for _ in range(len(service_metric_path))]

for idx,service in enumerate(service_metrics_path):
    for index,metric in enumerate(service):
        if len(metric) > 0:
            service_metrics[idx].append(pd.read_csv(metric[0]))
        else:
            service_metrics[idx].append(None)


for idx, instances in enumerate(instance_dir):
    for index,instance in enumerate(instances):
        _files = get_files(instance,'metric')
        for file in _files:
            df = pd.read_csv(file)
            for x,date in enumerate(dates):
                if(file.find(date) != -1 and service_metrics[idx][x] is not None):
                    service_metric = service_metrics[idx][x]
                    df = pd.concat([df,service_metric])
                    df.to_csv(file)
