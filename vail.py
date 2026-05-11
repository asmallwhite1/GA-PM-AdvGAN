# validate_with_verify.py
import os
import torch
import numpy as np
from tqdm import tqdm
from torchvision import transforms as T
from torch.utils.data import DataLoader
from PIL import Image

from loader import ImageNet

# ===== 你的统一验证接口 =====
from verifier import verify   # 假设你把那段代码放在 verifier.py

# ===== AdvGAN =====
from advGan_GEV2 import AdvGAN_Attack   # baseline 就换成 advGan_baseline

# =========================
# 配置区（只改这里）
# =========================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

GEN_CKPT = "output/GE+PM/inceptionv3/saved_model/netG_epoch_60.pth"

CLEAN_DIR = "./dataset/images"
ADV_DIR   = "./dataset/adv_images_tmp"   # 临时生成目录
CSV_PATH  = "./dataset/images.csv"

MODEL_DIR = "./models"   # tf_*.npy 所在目录
MODEL_NAMES = [
    "tf_inception_v3",
    "tf_inception_v4",
    "tf_inc_res_v2",
    "tf_resnet_v2_50",
    "tf_resnet_v2_101",
    "tf_resnet_v2_152",
]

BATCH_SIZE = 10
EPOCH_TAG = 60
LOG_FILE = "verify_results.log"

# =========================
# Step 1. 加载生成器
# =========================
def load_generator(ckpt_path):
    dummy_target = torch.nn.Identity()

    attack = AdvGAN_Attack(
        device=DEVICE,
        model=dummy_target,
        model_num_labels=1000,
        image_nc=3,
        box_min=0,
        box_max=1,
    )

    state = torch.load(ckpt_path, map_location=DEVICE)
    attack.netG.load_state_dict(state)
    attack.netG.eval().to(DEVICE)

    return attack


# =========================
# Step 2. 生成并保存对抗样本
# =========================
def generate_adv_images(attack):
    if not os.path.exists(ADV_DIR):
        os.makedirs(ADV_DIR)

    transform = T.Compose([T.ToTensor()])
    dataset = ImageNet(CLEAN_DIR, CSV_PATH, transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    print("==> Generating adversarial images...")

    for x, img_ids, _ in tqdm(loader):
        x = x.to(DEVICE)

        with torch.no_grad():
            adv = attack.generate(x)

        adv = adv.clamp(0, 1).cpu().numpy()
        adv = np.transpose(adv, (0, 2, 3, 1)) * 255.0
        adv = adv.astype(np.uint8)

        for i, name in enumerate(img_ids):
            Image.fromarray(adv[i]).save(os.path.join(ADV_DIR, name))


# =========================
# Step 3. 调用统一 verify 接口
# =========================
def run_verify():
    for model_name in MODEL_NAMES:
        verify(
            model_name=model_name,
            model_dir=MODEL_DIR,
            adv_dir=ADV_DIR,
            clean_dir=CLEAN_DIR,
            input_csv=CSV_PATH,
            epoch=EPOCH_TAG,
            log_file=LOG_FILE,
            batch_size=BATCH_SIZE
        )


# =========================
# 主入口
# =========================
def main():
    attack = load_generator(GEN_CKPT)
    generate_adv_images(attack)
    run_verify()
    print("==> All verification finished.")


if __name__ == "__main__":
    main()
