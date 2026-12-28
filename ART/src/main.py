import warnings
warnings.filterwarnings('ignore')
import os
import argparse
import yaml
import pandas as pd
import sys
sys.path.extend(['models', 'models/diagnosis_tasks', 'models/unified_representation'])
from models.diagnosis_tasks.diag_workflow import diag_workflow
from models.unified_representation.train import train
from utils.public_functions import load_samples, hash_init, save_json, save_pkl, load_pkl
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', default='tt', help='dataset config name under config/')
parser.add_argument('--output-dir', default=None, help='directory for ART output files')
parser.add_argument('--workflow', default='RCL', help='comma-separated workflow names, e.g. RCL or AD,FT,RCL')
parser.add_argument('--t-values', default='1,2,3,4,5,6,7,8,9,10', help='comma-separated RCL t_value values')
parser.add_argument('--epochs', type=int, default=None, help='override model_param.epochs from config')
args = parser.parse_args()

dataset = args.dataset
workflow = [item.strip() for item in args.workflow.split(',') if item.strip()]
t_values = [int(item) for item in args.t_values.split(',') if item.strip()]

# config
config = yaml.load(open(f'config/{dataset}.yaml', 'r'), Loader=yaml.FullLoader)
if args.epochs is not None:
    config['model_param']['epochs'] = args.epochs
cases = pd.read_csv(config['path']['case_path'])
ad_cases_label = load_pkl(config['path']['ad_case_path'])
node_hash, node_dict, type_hash, type_dict, channel_dict = hash_init(config['path']['hash_dir'])
print('load config.')
res_dir = args.output_dir if args.output_dir else f'res/{dataset}'
tmp_dir = f'{res_dir}/tmp'
model_path = f'{res_dir}/model.pkl'
res_path = f'{res_dir}/res.json'
os.makedirs(res_dir, exist_ok=True)

# pre-training
train_samples, test_samples = load_samples(config['path']['sample_dir'])
print('load samples.')


for index,sample in enumerate(train_samples):
    new_metric = []
    for f in sample[2]:
        truncated = f[:25].tolist()
        new_metric.append(truncated)
    (timestamp, graph, _) = sample
    train_samples[index] = (timestamp, graph,torch.tensor(new_metric))

for index,sample in enumerate(test_samples):
    new_metric = []
    for f in sample[2]:
        truncated = f[:25].tolist()
        new_metric.append(truncated)
    (timestamp, graph, _) = sample
    test_samples[index] = (timestamp,graph,torch.tensor(new_metric))

config['model_param']['channel_dim'] = 25


input_samples = train_samples if config['train_samples_num'] == 'whole' else train_samples[: config['train_samples_num']]
# print(input_samples)
model = train(input_samples, config['model_param'])
save_pkl(model_path, model)
print('model trained.')
# diagnosis tasks

all_eval_res = {}
for t_value in t_values:
    if 'RCL' in workflow:
        config['downstream_param']['RCL']['t_value'] = t_value
    print(f't_value{t_value}:')
    tmp_res, eval_res = diag_workflow(config['downstream_param'], model, train_samples, test_samples,
                                cases, ad_cases_label, 
                                node_dict, type_hash, type_dict, channel_dict=None,
                                workflow=workflow)
    all_eval_res[str(t_value)] = eval_res
# save output_results
os.makedirs(tmp_dir, exist_ok=True)
if 'AD' in tmp_res:
    save_json(f'{tmp_dir}/pre_interval.json', tmp_res['AD']['pre_interval'])
if 'FT' in tmp_res:
    save_json(f'{tmp_dir}/pre_types.json', tmp_res['FT']['pre_types'])
if 'RCL' in tmp_res:
    tmp_res['RCL']['rank_df'].to_csv(f'{tmp_dir}/rank_df.csv', index=False)
# save eval_results
save_json(res_path, all_eval_res)
