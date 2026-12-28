import os
import pandas as pd
import torch
import pickle
import json
import numpy as np
import re
from tqdm.auto import tqdm
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed

# --- 核心修正：在 read_csv_safe 中增加 engine 参数 ---
def read_csv_safe(path, engine='c', **kwargs):
    # 对于顽固的段错误，可以切换到更稳定的 'python' 引擎
    kwargs.setdefault("engine", engine)
    kwargs.setdefault("on_bad_lines", "skip")
    kwargs.pop("low_memory", None)
    kwargs.setdefault("encoding", "utf-8")
    kwargs.setdefault("encoding_errors", "ignore")
    try:
        return pd.read_csv(path, **kwargs)
    except Exception as e:
        print(f"读取文件 {path} 失败，错误: {e}")
        return pd.DataFrame()

def normalize_service_name(df, col_name, dataset_name):
    if col_name not in df.columns or df.empty:
        return df
    s = df[col_name].astype(str).str.strip()
    if dataset_name == "GAIA":
        s = s.str.split('.').str[-1]
    elif dataset_name in ["TT", "OB"]:
        s = s.str.replace(r'(-[a-f0-9]{8,}-[a-zA-Z0-9]{5,})$', '', regex=True)
        s = s.str.replace(r'(-[a-f0-9]{1,10})$', '', regex=True)
    elif dataset_name == "AIOPS":
        s = s.str.replace(r'(-\d+)$', '', regex=True)
        s = s.str.replace(r'2$', '', regex=True)
        s.loc[s == 'redis-cart'] = 'redis'
    df[col_name] = s
    return df

def process_graph_and_truth(node_map, edges_df, groundtruth_df, config, dataset_name):
    print("=" * 20, "步骤 2.1: 保存图与Ground Truth", "=" * 20)
    
    print(f"共发现 {len(node_map)} 个服务实例（节点）。")
    os.makedirs(config['graph_info_dir'], exist_ok=True)
    with open(os.path.join(config['graph_info_dir'], 'node_hash.pkl'), 'wb') as f: pickle.dump(node_map, f)
    
    edges_df['source'] = edges_df['parent_service'].map(node_map)
    edges_df['target'] = edges_df['service_name'].map(node_map)
    edges_df.dropna(inplace=True)
    src_nodes, dst_nodes = edges_df['source'].astype(int).tolist(), edges_df['target'].astype(int).tolist()
    os.makedirs(config['output_data_dir'], exist_ok=True)
    edges_json_path = os.path.join(config['output_data_dir'], 'edges.json')
    with open(edges_json_path, 'w') as f: json.dump([src_nodes, dst_nodes], f)
    print(f"调用图已保存: {edges_json_path}（{len(src_nodes)} 条边）")
    
    gtdf = normalize_service_name(groundtruth_df, 'service', dataset_name)
    gtdf['timestamp'] = pd.to_datetime(gtdf['st_time'], errors='coerce').dt.floor('s').astype('int64') // 10**9
    gtdf.dropna(subset=['timestamp'], inplace=True)
    gtdf['timestamp'] = gtdf['timestamp'].astype(int)
    cases_df = gtdf[['timestamp', 'level', 'service', 'anomaly_type']].rename(columns={'service': 'cmdb_id', 'anomaly_type': 'failure_type'})
    cases_df.to_csv(os.path.join(config['output_data_dir'], 'cases.csv'), index=False)
    print("Ground truth 已转换为 cases.csv 保存。")
    return edges_json_path


def _ensure_packages_for_log_embed():
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as e:
        raise RuntimeError("需要安装依赖：pip install sentence-transformers joblib") from e

# 请仅用这个优化后的函数替换您脚本中对应的旧版本
def build_log_features_simple(logs_df: pd.DataFrame, model: 'SentenceTransformer') -> (pd.DataFrame, int):
    """
    一个更简单、更稳定的日志特征构建器，使用优化的正则表达式来控制模板数量并提高速度。
    """
    if logs_df is None or logs_df.empty:
        return pd.DataFrame(), 0
    _ensure_packages_for_log_embed()
    
    print("正在使用【优化版】正则表达式策略生成日志模板...")
    logs = logs_df.copy()
    logs["timestamp"] = pd.to_datetime(logs["timestamp"], unit="s").dt.floor("min")
    
    # 1. 预处理，移除唯一ID前缀
    messages = logs["message"].fillna("").astype(str)
    # 对于 GAIA 数据集，它没有 TraceID 前缀，所以这一步是安全的
    messages = messages.str.replace(r'^TraceID: [a-f0-9]+ SpanID: [a-f0-9]+\s*', '', regex=True)
    
    # --- 核心优化：使用更贪婪、更高效的正则表达式来大幅减少模板数量 ---
    # 顺序依然重要
    regex_rules = [
        # 规则1: 匹配IP地址 (包括IPv4和IPv6的常见形式)
        (r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', ' <ip> '),
        (r'([0-9a-fA-F]{1,4}:){7,7}[0-9a-fA-F]{1,4}|([0-9a-fA-F]{1,4}:){1,7}:', ' <ip> '),

        # 规则2: 匹配各种带斜杠的路径
        (r'/\S+', ' <path> '),

        # 规则3: 匹配各种引号或括号内的内容，将其视为一个整体变量
        (r"'(.*?)'", r" <*> "),
        (r'"(.*?)"', r' <*> '),
        (r'\((.*?)\)', r' <()> '),
        (r'\[(.*?)\]', r' <[]> '),

        # 规则4: 匹配各种形式的ID、哈希值、编码字符串 (这是关键)
        # 匹配任何包含字母和数字、长度超过6的混合字符串
        (r'\b[a-zA-Z0-9-_.]{6,}\b', ' <id> '),

        # 规则5: 匹配所有数字 (整数和浮点数)
        (r'\b\d+\.\d+\b', ' <float> '),
        (r'\b\d+\b', ' <int> '),
        
        # 规则6: 将所有剩余的标点符号替换为空格
        (r'[=:,{}()]', ' '),
    ]
    
    templates = messages
    for pattern, replacement in tqdm(regex_rules, desc="应用正则规则"):
        templates = templates.str.replace(pattern, replacement, regex=True)
    
    # 移除多余的空格
    templates = templates.str.replace(r'\s+', ' ', regex=True).str.strip()
    
    logs['template_text'] = templates
    
    print("正在对生成的模板进行编码...")
    unique_templates = logs[['template_text']].drop_duplicates().dropna()
    
    if unique_templates.empty:
        print("警告: 未能从日志中生成任何模板。")
        return pd.DataFrame(), 0
        
    # --- 效率提升的关键 ---
    # 模板数量大幅减少后，这里的速度会快几个数量级
    print(f"发现 {len(unique_templates)} 个独特日志模板，正在批量编码...")
    
    embed_dim = model.get_sentence_embedding_dimension()
    embeddings = model.encode(unique_templates['template_text'].tolist(), batch_size=512, show_progress_bar=True, convert_to_tensor=True).cpu().numpy() # 增加 batch_size
    template_vectors_df = pd.DataFrame(embeddings, columns=[f"log_{i}" for i in range(embed_dim)])
    unique_templates = pd.concat([unique_templates.reset_index(drop=True), template_vectors_df], axis=1)
    
    print("正在使用 Pandas 向量化聚合特征...")
    log_counts = logs.groupby(['timestamp', 'service', 'template_text']).size().reset_index(name='count')
    merged_df = pd.merge(log_counts, unique_templates, on='template_text')
    
    feature_cols = [f"log_{i}" for i in range(embed_dim)]
    for col in feature_cols:
        merged_df[col] = merged_df[col] * merged_df['count']
        
    agg_spec = {col: 'sum' for col in feature_cols}
    agg_spec['count'] = 'sum'
    final_features = merged_df.groupby(['timestamp', 'service']).agg(agg_spec).reset_index()
    
    total_counts = final_features['count'].clip(lower=1)
    for col in feature_cols:
        final_features[col] = final_features[col] / total_counts
        
    final_features.rename(columns={'service': 'cmdb_id'}, inplace=True)
    if final_features.empty: return pd.DataFrame(), 0
    return final_features[['timestamp', 'cmdb_id'] + feature_cols], embed_dim

def _mad_series(s: pd.Series) -> float:
    med = np.median(s)
    return float(np.median(np.abs(s - med)))

def _robust_z(x: pd.Series, med: pd.Series, mad: pd.Series, eps: float = 1e-6) -> pd.Series:
    denom = (mad * 1.4826).replace(0, np.nan).fillna(eps)
    return (x - med) / denom

def build_trace_features_latency(traces_df: pd.DataFrame) -> (pd.DataFrame, int):
    if traces_df is None or traces_df.empty:
        return pd.DataFrame(), 0
    tdf = traces_df.copy()
    tdf["timestamp"] = pd.to_datetime(tdf["timestamp"], unit="s").dt.floor("min")
    if "duration" not in tdf.columns and "st_time" in tdf.columns and "ed_time" in tdf.columns:
        st = pd.to_datetime(tdf['st_time'], errors='coerce')
        ed = pd.to_datetime(tdf['ed_time'], errors='coerce')
        tdf['duration'] = (ed - st).dt.total_seconds() * 1000
    if 'duration' not in tdf.columns or tdf['duration'].isnull().all(): return pd.DataFrame(), 0
    tdf.dropna(subset=['duration'], inplace=True)
    span_to_service = tdf.set_index("span_id")["service_name"].to_dict()
    tdf["parent_service"] = tdf["parent_id"].map(span_to_service)
    tdf = tdf.dropna(subset=["parent_service", "service_name"])
    if tdf.empty: return pd.DataFrame(), 0
    tdf["status_code"] = pd.to_numeric(tdf["status_code"], errors="coerce").fillna(0).astype(int)
    tdf["error_flag"] = (tdf["status_code"] != 0).astype(int)
    grp_cols = ["timestamp", "parent_service", "service_name"]
    agg_df = tdf.groupby(grp_cols).agg(
        mean_latency=("duration", "mean"), p95_latency=("duration", lambda s: float(s.quantile(0.95))),
        count=("duration", "size"), error_sum=("error_flag", "sum"),
    ).reset_index()
    agg_df["error_rate"] = agg_df["error_sum"] / agg_df["count"].clip(lower=1)
    base = agg_df.groupby(["parent_service", "service_name"]).agg(
        mean_med=("mean_latency", "median"), mean_mad=("mean_latency", _mad_series),
        p95_med=("p95_latency", "median"), p95_mad=("p95_latency", _mad_series),
        count_med=("count", "median"), count_mad=("count", _mad_series),
        err_med=("error_rate", "median"), err_mad=("error_rate", _mad_series),
    ).reset_index()
    feat = agg_df.merge(base, on=["parent_service", "service_name"], how="left")
    source_cols = {'mean': 'mean_latency', 'p95': 'p95_latency', 'count': 'count', 'err': 'error_rate'}
    for key, source_col in source_cols.items():
        feat[f'z_{key}'] = _robust_z(feat[source_col], feat[f'{key}_med'], feat[f'{key}_mad'])
    feat["link_score"] = feat[["z_mean", "z_p95", "z_err"]].max(axis=1)
    out_g = feat.groupby(["timestamp", "parent_service"]).agg(
        out_mean_z=("z_mean", "mean"), out_p95_z=("z_p95", "mean"),
        out_err_z=("z_err", "mean"), out_vol_z=("z_count", "mean"),
        out_abn=("link_score", lambda s: int((s > 3).sum())),
    ).reset_index().rename(columns={"parent_service": "cmdb_id"})
    in_g = feat.groupby(["timestamp", "service_name"]).agg(
        in_mean_z=("z_mean", "mean"), in_p95_z=("z_p95", "mean"),
        in_err_z=("z_err", "mean"), in_vol_z=("z_count", "mean"),
        in_abn=("link_score", lambda s: int((s > 3).sum())),
    ).reset_index().rename(columns={"service_name": "cmdb_id"})
    node_feat = pd.merge(out_g, in_g, on=["timestamp", "cmdb_id"], how="outer").fillna(0.0)
    if node_feat.empty: return pd.DataFrame(), 0
    rename_map = {c: f'trace_{i}' for i, c in enumerate(node_feat.columns) if c not in ['timestamp', 'cmdb_id']}
    node_feat.rename(columns=rename_map, inplace=True)
    return node_feat, 10

def process_features_for_day(metrics_df, traces_df, logs_df, node_map, config):
    nodes = sorted(node_map.keys())
    metric_pivot, trace_node_feat_df, merged_log_feat_df = pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    
    if not metrics_df.empty:
        mdf = metrics_df.copy()
        mdf['timestamp'] = pd.to_datetime(mdf['timestamp'], unit='s').dt.floor('min')
        metric_pivot = mdf.groupby(['timestamp', 'cmdb_id', 'kpi_name'])['value'].mean().unstack(fill_value=0).reset_index()
        metric_pivot.columns.name = None
        metric_dim = max(len(metric_pivot.columns) - 2, 0)
        metric_pivot.columns = ['timestamp', 'cmdb_id'] + [f'metric_{i}' for i in range(metric_dim)]
    
    trace_node_feat_df, _ = build_trace_features_latency(traces_df)
    
    if logs_df is not None and not logs_df.empty:
        sentence_model = config.get("sentence_model")
        merged_log_feat_df, _ = build_log_features_simple(logs_df, sentence_model)
    
    all_dfs = [df for df in [metric_pivot, trace_node_feat_df, merged_log_feat_df] if not df.empty]
    if not all_dfs:
        return pd.DataFrame(columns=['timestamp', 'cmdb_id'])
        
    min_ts, max_ts = min(df['timestamp'].min() for df in all_dfs), max(df['timestamp'].max() for df in all_dfs)
    time_range = pd.date_range(start=min_ts, end=max_ts, freq='min')
    day_features_df = pd.DataFrame([(ts, node) for ts in time_range for node in nodes], columns=['timestamp', 'cmdb_id'])
    
    for df in all_dfs:
        day_features_df = day_features_df.merge(df, on=['timestamp', 'cmdb_id'], how='left')
    
    return day_features_df.sort_values(by=['timestamp', 'cmdb_id']).fillna(0.0)

def create_graph_from_edges(edges_path, num_nodes):
    try: import dgl
    except ImportError: raise ImportError("需要 DGL 库来创建图。请运行 'pip install dgl' (或适用于您 CUDA 版本的 dgl-cuXX)。")
    with open(edges_path, "r") as f: edges = json.load(f)
    return dgl.add_self_loop(dgl.graph((edges[0], edges[1]), num_nodes=num_nodes))

def create_pkl_samples(features_df, node_map, edges_path, config):
    print("\n" + "=" * 20, "步骤 4: 生成 PKL 样本文件", "=" * 20)
    num_nodes, graph = len(node_map), create_graph_from_edges(edges_path, len(node_map))
    
    # --- 核心修正：在设置索引前，对重复的 (timestamp, cmdb_id) 进行去重 ---
    # 这会保留每个 (timestamp, cmdb_id) 组合的第一条记录，确保索引的唯一性。
    print(f"去重前 features_df 的行数: {len(features_df)}")
    features_df = features_df.drop_duplicates(subset=['timestamp', 'cmdb_id'], keep='first')
    print(f"去重后 features_df 的行数: {len(features_df)}")

    features_df['timestamp'] = pd.to_datetime(features_df['timestamp'])
    features_df = features_df.set_index(['timestamp', 'cmdb_id'])
    
    feature_cols = [c for c in features_df.columns if c.startswith(('metric_', 'log_', 'trace_'))]
    if not feature_cols:
        raise ValueError("最终特征DataFrame中不包含任何特征列，无法创建样本。")
        
    unique_timestamps = features_df.index.get_level_values('timestamp').unique().sort_values()
    node_order = sorted(node_map.keys())
    full_multi_index = pd.MultiIndex.from_product([unique_timestamps, node_order], names=['timestamp', 'cmdb_id'])
    
    aligned_features = features_df[feature_cols].reindex(full_multi_index, fill_value=0.0)
    
    feature_array_3d = aligned_features.values.reshape(len(unique_timestamps), num_nodes, len(feature_cols))
    
    processed_data = [[int(ts.timestamp()), graph, torch.tensor(feat, dtype=torch.float32)] for ts, feat in zip(unique_timestamps, feature_array_3d)]
    
    samples_dir = os.path.join(config['output_data_dir'], 'samples')
    os.makedirs(samples_dir, exist_ok=True)
    samples_path = os.path.join(samples_dir, "samples.pkl")
    print(f"正在使用 torch.save() 高效保存样本到 {samples_path}...")
    torch.save(processed_data, samples_path)
    torch.save(processed_data, os.path.join(samples_dir, "train_samples.pkl"))
    torch.save(processed_data, os.path.join(samples_dir, "test_samples.pkl"))
    print("样本已保存。")

import gc # 确保在文件顶部导入垃圾回收模块
import shutil # 用于清理临时目录

# ==============================================================================
# 辅助函数：处理单个微批次 (请将此函数添加到您的脚本中)
# ==============================================================================
def process_batch_features(metrics_df, traces_df, logs_df, node_map, config, dataset_name):
    """
    一个独立的辅助函数，负责处理一个微批次的数据，返回最终对齐的特征DataFrame。
    """
    # 1. 日志特征提取 (因为批次很小，通常不需要再内部分块)
    all_log_features_df = pd.DataFrame()
    if not logs_df.empty:
        logs_df = standardize_time_column(logs_df, ['TimeUnixNano'], is_nano=True)
        if 'timestamp' in logs_df.columns:
            try:
                # 尝试从JSON提取日志，如果失败则直接使用原列
                if 'Log' in logs_df.columns and isinstance(logs_df['Log'].iloc[0], str) and logs_df['Log'].iloc[0].startswith('{'):
                    logs_df['message'] = logs_df['Log'].apply(lambda s: json.loads(s).get('log', '') if isinstance(s, str) else s)
                    logs_df = logs_df.drop(columns=['Log'])
                elif 'Log' in logs_df.columns: # 如果不是JSON，直接重命名
                    logs_df.rename(columns={'Log': 'message'}, inplace=True)

                logs_df = normalize_service_name(logs_df, 'PodName', dataset_name).rename(columns={'PodName': 'service'})
                
                # 调用 build_log_features_simple
                all_log_features_df, _ = build_log_features_simple(logs_df, config['sentence_model'])
            except Exception as e:
                print(f"    处理日志特征时出错: {e}")

    # 2. Metric/Trace 标准化
    if not metrics_df.empty:
        metrics_df = standardize_time_column(metrics_df, ['TimeStamp', 'Time'], is_nano=False)
        metrics_df = normalize_service_name(metrics_df, 'cmdb_id' if 'cmdb_id' in metrics_df.columns else 'PodName', dataset_name)
        if 'PodName' in metrics_df.columns and 'cmdb_id' not in metrics_df.columns:
             metrics_df.rename(columns={'PodName': 'cmdb_id'}, inplace=True)
    if not traces_df.empty:
        traces_df = normalize_service_name(traces_df, 'PodName', dataset_name)

    # 3. 调用总的特征对齐函数
    # 注意：这里的 process_features_for_day 是您脚本中已有的函数
    return process_features_for_day(metrics_df, traces_df, all_log_features_df, node_map)


# ==============================================================================
# 4. 主执行函数 (最终内存优化版：微批次流式处理)
# ==============================================================================
def main(config):
    # --- 步骤 0, 1, 2: 初始化、建图、生成GT (这部分完全不变) ---
    raw_data_root = config["raw_data_root"]
    # ... (此处省略所有到 edges_path = ... 的代码，请确保它们在您的脚本中是完整的) ...
    path_parts = raw_data_root.lower().strip(os.sep).split(os.sep)
    dataset_name = next((ds for ds in ["gaia", "aiops", "tt", "ob"] for part in reversed(path_parts) if ds in part), "UNKNOWN").upper()
    print(f"========== 准备运行数据集: {dataset_name} ==========")
    _ensure_packages_for_log_embed()
    from sentence_transformers import SentenceTransformer
    print("正在预加载句向量模型...");
    log_model_name = config.get("log_embed_model", "sentence-transformers/all-mpnet-base-v2")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config["sentence_model"] = SentenceTransformer(log_model_name, device=device)
    print("\n" + "="*20, "步骤 1: 发现数据文件", "="*20)
    date_folders = sorted([d for d in os.listdir(raw_data_root) if os.path.isdir(os.path.join(raw_data_root, d))])
    all_trace_files, all_gt_files, all_abnormal_traceid_files = [], [], []
    for date_folder in date_folders:
        date_path = os.path.join(raw_data_root, date_folder)
        for data_type, file_list in [('trace', all_trace_files), ('groundtruth', all_gt_files), ('traceid', all_abnormal_traceid_files)]:
            data_dir = os.path.join(date_path, data_type)
            if data_type == 'groundtruth' and os.path.exists(os.path.join(date_path, 'groundtruth.csv')):
                 file_list.append(os.path.join(date_path, 'groundtruth.csv'))
            if os.path.isdir(data_dir):
                file_list.extend([os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.lower().endswith('.csv')])
    print(f"发现 {len(date_folders)} 天的数据: {len(all_trace_files)} trace, {len(all_gt_files)} groundtruth, {len(all_abnormal_traceid_files)} traceid 文件。")
    print("\n" + "="*20, "步骤 2: 构建图与生成Ground Truth", "="*20)
    all_abnormal_trace_ids = set()
    if all_abnormal_traceid_files:
        for f in tqdm(all_abnormal_traceid_files, desc="加载异常TraceID"):
            ids_df = read_csv_safe(f, usecols=[0], header=None)
            if not ids_df.empty: all_abnormal_trace_ids.update(ids_df[0].astype(str).tolist())
    required_cols = ['TraceID', 'SpanID', 'ParentID', 'PodName', 'StartTimeUnixNano']
    rename_map = {'TraceID': 'trace_id', 'SpanID': 'span_id', 'ParentID': 'parent_id', 'PodName': 'service_name', 'StartTimeUnixNano': 'st_time'}
    all_nodes, gt_from_traceids = set(), []
    global_span_to_service_map = {}
    for f in tqdm(all_trace_files, desc="全局扫描Trace文件"):
        chunk = read_csv_safe(f, usecols=lambda c: c in required_cols)
        if chunk.empty: continue
        chunk.rename(columns=rename_map, inplace=True)
        chunk = normalize_service_name(chunk, 'service_name', dataset_name)
        all_nodes.update(chunk['service_name'].dropna().unique())
        chunk.dropna(subset=['span_id', 'service_name'], inplace=True)
        global_span_to_service_map.update(chunk.set_index('span_id')['service_name'].to_dict())
        if all_abnormal_trace_ids:
            abnormal_spans = chunk[chunk['trace_id'].isin(all_abnormal_trace_ids)]
            if not abnormal_spans.empty:
                gt_chunk = abnormal_spans[['st_time', 'service_name']].copy()
                gt_chunk.rename(columns={'service_name': 'service'}, inplace=True)
                gt_chunk['anomaly_type'] = 'trace_id_fault'
                gt_from_traceids.append(gt_chunk)
    all_edges_list = []
    for f in tqdm(all_trace_files, desc="构建边"):
        chunk = read_csv_safe(f, usecols=lambda c: c in required_cols)
        if chunk.empty: continue
        chunk.rename(columns=rename_map, inplace=True)
        chunk = normalize_service_name(chunk, 'service_name', dataset_name)
        chunk['parent_service'] = chunk['parent_id'].map(global_span_to_service_map)
        edges = chunk[['parent_service', 'service_name']].dropna().drop_duplicates()
        if not edges.empty: all_edges_list.append(edges)
    gt_from_traceids_df = pd.concat(gt_from_traceids, ignore_index=True).drop_duplicates() if gt_from_traceids else pd.DataFrame()
    if not gt_from_traceids_df.empty:
        gt_from_traceids_df['st_time'] = pd.to_datetime(gt_from_traceids_df['st_time'], unit='ns')
        gt_from_traceids_df = normalize_service_name(gt_from_traceids_df, 'service', dataset_name)
    existing_gt_df = pd.concat([read_csv_safe(p) for p in all_gt_files], ignore_index=True) if all_gt_files else pd.DataFrame()
    if not existing_gt_df.empty:
        existing_gt_df = normalize_service_name(existing_gt_df, 'service', dataset_name)
    full_gt_df = pd.concat([existing_gt_df, gt_from_traceids_df], ignore_index=True)
    if not full_gt_df.empty:
        full_gt_df['st_time'] = pd.to_datetime(full_gt_df['st_time'], errors='coerce')
        full_gt_df.dropna(subset=['st_time', 'service'], inplace=True)
        full_gt_df['st_time_sec_for_dedup'] = full_gt_df['st_time'].dt.floor('s')
        full_gt_df.drop_duplicates(subset=['st_time_sec_for_dedup', 'service'], keep='first', inplace=True)
        full_gt_df.drop(columns=['st_time_sec_for_dedup'], inplace=True)
    node_list = sorted(list(all_nodes))
    node_map = {name: i for i, name in enumerate(node_list)}
    full_edges_df = pd.concat(all_edges_list, ignore_index=True).drop_duplicates() if all_edges_list else pd.DataFrame()
    edges_path = process_graph_and_truth(node_map, full_edges_df, full_gt_df, config, dataset_name)

    # --- 步骤 3: 按时间窗口处理特征并保存 ---
    print("\n" + "=" * 20, "步骤 3: 按时间窗口处理特征并保存", "=" * 20)
    temp_features_dir = os.path.join(config['output_data_dir'], 'temp_features')
    if os.path.exists(temp_features_dir):
        shutil.rmtree(temp_features_dir) # 清理旧的临时文件
    os.makedirs(temp_features_dir, exist_ok=True)
    
    time_pattern = re.compile(r'(\d{2})_(\d{2})_')

    # 3a. 将所有文件按天和时间戳分组
    all_files_by_day_ts = {}
    for date_folder in date_folders:
        all_files_by_day_ts[date_folder] = {}
        date_path = os.path.join(raw_data_root, date_folder)
        day_date = pd.to_datetime(date_folder)
        for data_type in ['metric', 'trace', 'log']:
            data_dir = os.path.join(date_path, data_type)
            if os.path.isdir(data_dir):
                for f in os.listdir(data_dir):
                    if f.lower().endswith('.csv'):
                        match = time_pattern.search(f)
                        if match:
                            ts_key = day_date + pd.Timedelta(hours=int(match.group(1)), minutes=int(match.group(2)))
                            if ts_key not in all_files_by_day_ts[date_folder]:
                                all_files_by_day_ts[date_folder][ts_key] = {'metric': [], 'trace': [], 'log': []}
                            all_files_by_day_ts[date_folder][ts_key][data_type].append(os.path.join(data_dir, f))

    # 3b. 遍历每一天，按时间窗口进行批处理
    for date_folder, files_by_ts in tqdm(all_files_by_day_ts.items(), desc="按天处理进度"):
        print(f"\n--- 正在处理日期: {date_folder} ---")
        sorted_timestamps = sorted(files_by_ts.keys())
        if not sorted_timestamps: continue

        BATCH_SIZE_MINUTES = 5
        batch_start_time = sorted_timestamps[0]
        batch_files = {'metric': [], 'trace': [], 'log': []}
        batch_counter = 0

        for i, ts in enumerate(tqdm(sorted_timestamps, desc=f"处理 {date_folder} 时间窗口", leave=False)):
            for data_type in batch_files.keys():
                batch_files[data_type].extend(files_by_ts[ts].get(data_type, []))

            if ts >= batch_start_time + pd.Timedelta(minutes=BATCH_SIZE_MINUTES - 1) or i == len(sorted_timestamps) - 1:
                batch_counter += 1
                if not any(batch_files.values()): # 如果批次为空则跳过
                    if i < len(sorted_timestamps) - 1: batch_start_time = sorted_timestamps[i + 1]
                    continue

                print(f"\n  处理批次 {batch_counter} (时间窗口: {batch_start_time} to {ts})")
                
                metrics_df = pd.concat([read_csv_safe(p) for p in batch_files['metric']], ignore_index=True) if batch_files['metric'] else pd.DataFrame()
                traces_df = pd.concat([read_csv_safe(p) for p in batch_files['trace']], ignore_index=True) if batch_files['trace'] else pd.DataFrame()
                logs_df = pd.concat([read_csv_safe(p) for p in batch_files['log']], ignore_index=True) if batch_files['log'] else pd.DataFrame()
                print(f"    批次加载完毕: M({len(metrics_df)}), T({len(traces_df)}), L({len(logs_df)})")

                batch_features = process_batch_features(metrics_df, traces_df, logs_df, node_map, config, dataset_name)

                if not batch_features.empty:
                    temp_file_path = os.path.join(temp_features_dir, f'features_{date_folder}_batch_{batch_counter}.pkl')
                    print(f"    将批次特征保存到临时文件: {temp_file_path}")
                    batch_features.to_pickle(temp_file_path)

                print("    释放批次内存...")
                del metrics_df, traces_df, logs_df, batch_features
                gc.collect()

                batch_files = {'metric': [], 'trace': [], 'log': []}
                if i < len(sorted_timestamps) - 1:
                    batch_start_time = sorted_timestamps[i + 1]

    # --- 步骤 4 & 5: 合并、标准化与保存 ---
    print("\n" + "=" * 20, "步骤 4: 合并所有临时特征文件", "=" * 20)
    temp_files = [os.path.join(temp_features_dir, f) for f in os.listdir(temp_features_dir) if f.endswith('.pkl')]
    if not temp_files: raise ValueError("未能从任何一天的数据中生成特征。")

    all_features = [pd.read_pickle(f) for f in tqdm(temp_files, desc="加载临时特征")]
    features_df = pd.concat(all_features, ignore_index=True)

    del all_features
    shutil.rmtree(temp_features_dir)
    gc.collect()

    print("\n" + "="*20, "步骤 5: 全局特征标准化", "="*20)
    feature_cols = [c for c in features_df.columns if c.startswith(('metric_', 'log_', 'trace_'))]
    if feature_cols:
        features_df[feature_cols] = StandardScaler().fit_transform(features_df[feature_cols])

    final_metric_dim = len([c for c in features_df.columns if c.startswith('metric_')])
    final_log_dim = len([c for c in features_df.columns if c.startswith('log_')])
    final_trace_dim = len([c for c in features_df.columns if c.startswith('trace_')])
    print(f"\n特征处理完成。最终维度 => Metric: {final_metric_dim}, Log: {final_log_dim}, Trace: {final_trace_dim}, Total: {len(feature_cols)}")

    create_pkl_samples(features_df, node_map, edges_path, config)

    dims_info = {'metric_dim': final_metric_dim, 'log_dim': final_log_dim, 'trace_dim': final_trace_dim, 'total_dim': len(feature_cols)}
    dims_path = os.path.join(config['output_data_dir'], 'feature_dimensions.json')
    with open(dims_path, 'w') as f: json.dump(dims_info, f, indent=4)
    print(f"\n特征维度信息已保存: {dims_path}")
    print(json.dumps(dims_info, indent=4))
    print("\n数据集预处理完成。")

if __name__ == "__main__":
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_config = {
        "raw_data_root": os.environ.get("DEEPHUNT_RAW_TT_DIR", os.path.join(PROJECT_ROOT, "data", "raw", "tt")),
        "output_data_dir": os.path.join(PROJECT_ROOT, "data", "tt_dataset"),
        "graph_info_dir": os.path.join(PROJECT_ROOT, "data", "tt_dataset", "graphs_info"),
        "log_embed_model": "sentence-transformers/all-mpnet-base-v2",
        "drain_state_dir": os.path.join(PROJECT_ROOT, "data", "tt_dataset", "drain_state"),
    }
    
    print("最终配置:")
    print(json.dumps(dataset_config, indent=2))
    main(dataset_config)

 