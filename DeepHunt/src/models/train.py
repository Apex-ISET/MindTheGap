from models.layers import *
from tqdm import tqdm
from models.noise_engineering import data_aug
import time
import torch # 确保 torch 已导入

def train(samples, config):
    # --- 超参数 ---
    batch_size = config['batch_size']
    epochs = config['epochs']
    in_dim = config['in_dim']
    hidden_dim = config['hidden_dim']
    out_dim = config['out_dim']
    dropout = mask_rate = config['noise_rate']
    num_layers = config['num_layers']
    norm = config['norm']
    aug_multiple = config['aug_multiple']
    
    # --- 早停机制参数 ---
    PATIENCE = 1000
    early_stop_threshold = 1e-3
    prev_loss = np.inf
    stop_count = 0
    
    # --- 新增: 1. 定义计算设备 ---
    # 检查CUDA（GPU）是否可用，如果可用则使用cuda，否则回退到cpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"将使用设备进行训练: {device}")

    # --- 模型初始化 ---
    model = GraphSAGE(in_dim, hidden_dim, out_dim, dropout, mask_rate, num_layers, norm)
    # --- 新增: 2. 将模型迁移到指定设备 (GPU) ---
    # 这一步会将模型的所有参数和缓冲区都移动到GPU上
    model.to(device)
    best_state_dict = model.state_dict()

    # --- 损失函数与优化器 ---
    modal_loss = ModalLoss(config['feat_span'])
    opt = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.1, patience=5)
    dataloader = create_dataloader(samples, batch_size, shuffle=False)
    
    start_time = time.time()
    
    # --- 训练循环 ---
    for epoch in tqdm(range(epochs)):
        epoch_start = time.time()
        running_loss = []
        for batch_samples in dataloader:
            for _ in range(aug_multiple):
                _, graphs, inputs = batch_samples

                # --- 新增: 3. 将每批次的数据迁移到指定设备 (GPU) ---
                # 就像把原材料送到GPU这台机器上进行加工
                graphs = graphs.to(device)
                inputs = inputs.to(device)

                opt.zero_grad()
                aug_gs, aug_inputs = data_aug(graphs, inputs, model.mask_rate)
                
                # 修复0入度节点问题
                import dgl
                if isinstance(aug_gs, list):
                    aug_gs = [dgl.add_self_loop(g) for g in aug_gs]
                else:
                    aug_gs = dgl.add_self_loop(aug_gs)
                
                # 现在，模型和数据都在GPU上，计算会自动在GPU上进行
                outputs = model(aug_gs, aug_inputs)
                loss = modal_loss(outputs, aug_inputs)
                loss.backward()

                # --- (可选但推荐) 新增: 梯度裁剪 ---
                # 这是一个"安全网"，防止梯度爆炸导致数值不稳定
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
                opt.step()
                # .item() 会自动将GPU上的标量损失值传回CPU
                running_loss.append(loss.item())

        epoch_loss = np.mean(running_loss)
        if prev_loss - epoch_loss < early_stop_threshold:
            stop_count += 1
            if stop_count == PATIENCE:
                print('触发早停机制 (Early stopping)')
                model.load_state_dict(best_state_dict)
                break
        else:
            best_state_dict = model.state_dict()
            stop_count = 0
            prev_loss = epoch_loss
        
        if epoch % 50 == 0:
            print(f'轮次 {epoch} 损失: {epoch_loss}')
        scheduler.step(np.mean(running_loss))

    total_time = time.time() - start_time
    # 避免在早停时除以总epochs
    actual_epochs = epoch + 1
    average_time = total_time / actual_epochs

    print(f'训练在 {total_time:.4f} 秒内完成 ({average_time:.4f} 秒/轮)')
    # 返回的模型也位于GPU上
    return model