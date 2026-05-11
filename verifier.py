import os
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from torchvision import transforms as T
from tqdm import tqdm

from loader import ImageNet
from Normalize import TfNormalize
from PIL import Image

# ====== 目标模型 ======
from torch_nets import (
    tf_inception_v3,
    tf_inception_v4,
    tf_resnet_v2_50,
    tf_resnet_v2_101,
    tf_resnet_v2_152,
    tf_inc_res_v2,
    tf_adv_inception_v3,
    tf_ens3_adv_inc_v3,
    tf_ens4_adv_inc_v3,
    tf_ens_adv_inc_res_v2,
)

# ====== 隐蔽性指标 ======
from skimage.metrics import structural_similarity as  ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

# 如果你后面要 LPIPS，这里预留
import lpips
lpips_fn = lpips.LPIPS(net='alex').cuda()
lpips_fn.eval()



# =========================
# 模型加载
# =========================
def get_model(net_name, model_dir):
    model_path = os.path.join(model_dir, net_name + '.npy')

    name_map = {
        'tf_inception_v3': tf_inception_v3,
        'tf_inception_v4': tf_inception_v4,
        'tf_resnet_v2_50': tf_resnet_v2_50,
        'tf_resnet_v2_101': tf_resnet_v2_101,
        'tf_resnet_v2_152': tf_resnet_v2_152,
        'tf_inc_res_v2': tf_inc_res_v2,
        'tf_adv_inception_v3': tf_adv_inception_v3,
        'tf_ens3_adv_inc_v3': tf_ens3_adv_inc_v3,
        'tf_ens4_adv_inc_v3': tf_ens4_adv_inc_v3,
        'tf_ens_adv_inc_res_v2': tf_ens_adv_inc_res_v2,
    }

    if net_name not in name_map:
        raise ValueError(f"Unknown model: {net_name}")

    net = name_map[net_name]

    model = nn.Sequential(
        TfNormalize('tensorflow'),
        net.KitModel(model_path).eval().cuda(),
    )
    return model


# =========================
# 隐蔽性指标计算
# =========================
def calc_stealth_metrics(x, adv):
    """
    x, adv: (B,3,H,W), range [0,1]
    """
    diff = adv - x

    # ---------- 范数指标 ----------
    linf = diff.abs().max().item()
    l2 = torch.norm(diff.view(diff.size(0), -1), dim=1).mean().item()

    # ---------- LPIPS ----------
    # LPIPS 要求输入范围 [-1, 1]
    x_lp = x * 2 - 1
    adv_lp = adv * 2 - 1

    with torch.no_grad():
        lpips_val = lpips_fn(x_lp, adv_lp).mean().item()

    # ---------- PSNR / SSIM ----------
    psnr_list, ssim_list = [], []

    x_np = x.detach().cpu().numpy()
    adv_np = adv.detach().cpu().numpy()

    for i in range(x_np.shape[0]):
        x_i = np.transpose(x_np[i], (1, 2, 0))
        adv_i = np.transpose(adv_np[i], (1, 2, 0))

        psnr_list.append(psnr(x_i, adv_i, data_range=1.0))
        ssim_list.append(ssim(x_i, adv_i, channel_axis=-1, data_range=1.0))

    return {
        "Linf": linf,
        "L2": l2,
        "PSNR": float(np.mean(psnr_list)),
        "SSIM": float(np.mean(ssim_list)),
        "LPIPS": lpips_val,
    }




# =========================
# 统一验证接口
# =========================
def verify(
    model_name,
    model_dir,
    adv_dir,
    clean_dir,
    input_csv,
    epoch,
    log_file,
    batch_size=10
):
    model = get_model(model_name, model_dir)

    adv_set = ImageNet(adv_dir, input_csv, T.Compose([T.ToTensor()]))
    clean_set = ImageNet(clean_dir, input_csv, T.Compose([T.ToTensor()]))

    adv_loader = DataLoader(
        adv_set, batch_size=batch_size,
        shuffle=False, num_workers=8, pin_memory=True
    )
    clean_loader = DataLoader(
        clean_set, batch_size=batch_size,
        shuffle=False, num_workers=8, pin_memory=True
    )

    total, success = 0, 0
    stealth_records = []

    for (adv_x, _, gt), (x, _, _) in tqdm(zip(adv_loader, clean_loader), total=len(adv_loader)):
        adv_x = adv_x.cuda()
        x = x.cuda()
        gt = gt.cuda()

        with torch.no_grad():
            pred = model(adv_x)[0].argmax(1)
            success += (pred != (gt + 1)).sum().item()
            total += adv_x.size(0)

        stealth_records.append(calc_stealth_metrics(x, adv_x))

    # ===== 汇总 =====
    ASR = success / total

    avg_metrics = {
        k: float(np.mean([r[k] for r in stealth_records]))
        for k in stealth_records[0]
    }

    log_str = f"""
[Verification @ Epoch {epoch}]
Model: {model_name}
ASR: {ASR:.4%}
L∞: {avg_metrics['Linf']:.6f}
L2: {avg_metrics['L2']:.6f}
PSNR: {avg_metrics['PSNR']:.2f}
SSIM: {avg_metrics['SSIM']:.4f}
LPIPS: {avg_metrics['LPIPS']:.4f}
----------------------------------
"""

    print(log_str)

    with open(log_file, "a", encoding="utf-8") as f:
        f.write(log_str)

