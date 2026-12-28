import torch
import numpy as np

def data_aug(g, features, mask_rate):
    # 随机掩码一部分节点
    # 这部分 mask 是在 PyTorch 中直接创建的，它会自动继承 g 所在的设备
    mask = torch.rand(g.number_of_nodes(), device=g.device) < mask_rate

    # --- 核心修改在这里 ---
    # 1. 创建一个 numpy 数组 (在 CPU 上)
    numpy_mask = np.random.choice([0, 1], size=features.shape[-1], p=[mask_rate, 1 - mask_rate])
    # 2. 将 numpy 数组转换为 PyTorch 张量 (默认在 CPU 上)
    tensor_mask = torch.from_numpy(numpy_mask).float()
    # 3. (新增步骤) 将这个新的张量移动到与输入特征相同的设备上 (GPU)
    tensor_mask = tensor_mask.to(features.device)
    
    # 现在，features 和 tensor_mask 都在同一个设备上，可以安全地进行乘法
    z = features * tensor_mask
    
    # unsqueeze(-1) 会自动在正确的设备上操作
    z = torch.where(mask.unsqueeze(-1), torch.zeros_like(z), z)
    return g, z