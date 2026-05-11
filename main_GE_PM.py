# 功能：设置随机种子、加载模型和数据、初始化 AdvGAN 攻击框架并训练
# =========================================================

from loader import ImageNet              # 自定义数据加载类，用于加载 ImageNet 样本及标签
import torch                             # PyTorch 主库
from torchvision import transforms as T   # 图像预处理模块
from torch.utils.data import DataLoader   # 批量数据加载器
import os, random, numpy as np
from Normalize import Normalize           # 自定义归一化模块，对输入图像标准化
import argparse                           # 命令行参数解析
import pretrainedmodels                   # 第三方预训练模型库
import multiprocessing                    # Python 多进程模块

# =========================================================
# 指定运行设备：优先使用 GPU
# =========================================================
device = "cuda" if torch.cuda.is_available() else "cpu"

# =========================================================
# 定义输入图像预处理步骤（Inception 系列一般是 299×299）
# =========================================================
transforms = T.Compose([
    T.Resize((299, 299)),
    T.ToTensor()
])

# =========================================================
# 固定随机种子，确保实验结果可复现
# =========================================================
def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

# =========================================================
# 定义命令行参数
# =========================================================
parser = argparse.ArgumentParser()

# ---- 基本运行参数 ----
parser.add_argument('--seed', type=int, default=2023)
parser.add_argument('--batch_size', type=int, default=10)
parser.add_argument('--num_workers', type=int, default=0)  # Windows 建议 0，避免显存/重复加载问题

# ---- 模型/训练 ----
parser.add_argument('--model', type=str, default="inceptionv3")     # inceptionv3 / inceptionv4 / inceptionresnetv2 / resnet152
parser.add_argument('--epochs', type=int, default=60)
parser.add_argument('--save_path', type=str, default="output/MyGE/inceptionv3/")
parser.add_argument('--exp_name', type=str, default="GE")           # baseline / GE

# ---- 核心权重（与你当前 IGE_advGANV3 两阶段版本推荐对齐）----
parser.add_argument('--adv_lambda', type=float, default=1.5)        # 主损失：-CE 权重
parser.add_argument('--gan_w', type=float, default=0.0, help='0.0 disables GAN branch')
parser.add_argument('--eps', type=float, default=16.0/255.0)        # L_inf 预算

# ---- stage2 的 EOT/GE 参数（注意：两阶段逻辑在 IGE_advGANV3 内部自动切换）----
parser.add_argument('--N', type=int, default=4, help='EOT repeats used in stage2 (suggest 3~6)')
parser.add_argument('--sigma', type=int, default=8, help='EOT noise std in pixel (suggest 4~8; 16 often too strong)')
parser.add_argument('--align_w', type=float, default=0.06, help='GE alignment base weight (suggest 0.04~0.08)')
parser.add_argument('--rho', type=float, default=0.05, help='GE sign consistency weight (suggest 0.0~0.08)')

# ---- 两阶段/增强相关超参（直接透传给 IGE_advGANV3.__init__）----
parser.add_argument('--stage1_epochs', type=int, default=20, help='Stage1 epochs (clean whitebox)')
parser.add_argument('--stage2_warmup', type=int, default=6, help='Warmup epochs for stage2 aug/ge ramp-up')
parser.add_argument('--use_lowres', action='store_true', help='Enable low-res perturbation head (recommended)')
parser.add_argument('--lowres_size', type=int, default=149, help='Low-res size for 299 input (suggest 149)')
parser.add_argument('--clean_w_stage2', type=float, default=0.50)
parser.add_argument('--aug_w_stage2', type=float, default=0.50)
parser.add_argument('--di_prob_stage2', type=float, default=0.70)

# ---- margin（可选，不建议太大）----
parser.add_argument('--use_margin', action='store_true', help='Enable margin term (default off)')
parser.add_argument('--margin_gamma', type=float, default=0.20)

# ---- 学习率/调度（维持你之前比较稳的配置）----
parser.add_argument('--change_thres', nargs='+', default=[10, 20, 30, 40, 50])
parser.add_argument('--d_ranges', nargs='+', default=[1, 1, 1, 1, 1])
parser.add_argument('--g_ranges', nargs='+', default=[1, 1, 1, 1, 1])
parser.add_argument('--d_lrs', nargs='+', default=[1e-4, 1e-4, 1e-4, 1e-4, 1e-4])
parser.add_argument('--g_lrs', nargs='+', default=[2e-4, 2e-4, 2e-4, 1e-4, 1e-4])

# ---- Debug ----
parser.add_argument('--debug_every', type=int, default=50)

# 解析参数
args = parser.parse_args()

# list 参数转类型
args.change_thres = [int(t) for t in args.change_thres]
args.d_ranges = [int(t) for t in args.d_ranges]
args.g_ranges = [int(t) for t in args.g_ranges]
args.d_lrs = [float(t) for t in args.d_lrs]
args.g_lrs = [float(t) for t in args.g_lrs]

print(args)

# =========================================================
# 固定随机种子
# =========================================================
set_seed(args.seed)

# =========================================================
# 根据实验名称选择攻击模块
# =========================================================
if 'baseline' in args.exp_name:
    from advGan_baseline import AdvGAN_Attack
elif 'GE' in args.exp_name:
    # 你现在的两阶段版本（你发的 IGE_advGANV3）
    from IGE_advGANV3 import AdvGAN_Attack
else:
    raise ValueError(f"Unknown exp_name={args.exp_name}. Use baseline or GE.")

# =========================================================
# 加载目标分类模型（pretrainedmodels）
# =========================================================
model_ctor = eval(f"pretrainedmodels.{args.model}")
mean = np.array([0.485, 0.456, 0.406])
std  = np.array([0.229, 0.224, 0.225])

model = torch.nn.Sequential(
    Normalize(mean, std),
    model_ctor(num_classes=1000, pretrained='imagenet').eval().to(device)
)

# =========================================================
# 构建数据集与 DataLoader
# =========================================================
X = ImageNet("./dataset/images", "./dataset/images.csv", transforms)
data_loader = DataLoader(
    X,
    batch_size=args.batch_size,
    shuffle=False,
    pin_memory=True,
    num_workers=args.num_workers
)

# =========================================================
# 初始化 AdvGAN 攻击器
# =========================================================
# baseline 和 IGE_advGANV3 的 __init__ 形参不一定完全一致，所以分开写更稳
if 'baseline' in args.exp_name:
    attack = AdvGAN_Attack(
        device, model, 1000, 3, 0, 1,
        save_path=args.save_path,
        adv_lambda=args.adv_lambda,
        pert_lambda=0.005,     # baseline 里一般需要这个；不追求你现在两阶段的内部覆盖
        gan_w=args.gan_w,
        N=args.N,
        epochs=args.epochs,
        change_thres=args.change_thres,
        d_ranges=args.d_ranges,
        g_ranges=args.g_ranges,
        d_lrs=args.d_lrs,
        g_lrs=args.g_lrs,
        exp_name=args.exp_name,
        rho=args.rho,
        sigma=args.sigma,
    )
else:
    # GE（IGE_advGANV3）：两阶段+lowres+mix+warmup 全部在内部自动切换
    attack = AdvGAN_Attack(
        device, model, 1000, 3, 0, 1,
        save_path=args.save_path,

        adv_lambda=args.adv_lambda,
        gan_w=args.gan_w,
        N=args.N,
        epochs=args.epochs,
        change_thres=args.change_thres,
        d_ranges=args.d_ranges,
        g_ranges=args.g_ranges,
        d_lrs=args.d_lrs,
        g_lrs=args.g_lrs,

        exp_name=args.exp_name,

        # stage2 的 EOT/GE 基础强度（会由内部 warmup 渐进打开）
        rho=args.rho,
        sigma=args.sigma,
        align_w=args.align_w,
        eps=args.eps,

        # 两阶段/增强配置（与你当前“提迁移更稳”的版本对齐）
        stage1_epochs=args.stage1_epochs,
        stage2_warmup=args.stage2_warmup,
        use_lowres=bool(args.use_lowres) or True,   # ✅建议默认开；如果你真要关，用 --use_lowres 不传也会 True
        lowres_size=args.lowres_size,
        clean_w_stage2=args.clean_w_stage2,
        aug_w_stage2=args.aug_w_stage2,
        di_prob_stage2=args.di_prob_stage2,
    )

# =========================================================
# 覆盖一些“运行期开关”
# 注意：不要再手动改 attack.use_di/use_eot_noise/use_ge 等；
# 这些都由 IGE_advGANV3 的 _set_stage(epoch) 自动切换，否则你会把两阶段逻辑弄乱。
# =========================================================
if hasattr(attack, "debug_every"):
    attack.debug_every = int(args.debug_every)

# margin（可选）
if hasattr(attack, "use_margin"):
    attack.use_margin = bool(args.use_margin)
if hasattr(attack, "margin_gamma"):
    attack.margin_gamma = float(args.margin_gamma)

# =========================================================
# 主函数：执行训练过程
# =========================================================
def main():
    # ==== Sanity check（强烈建议保留）====
    images, _, labels = next(iter(data_loader))
    images = images.to(device)
    labels = labels.to(device)

    with torch.no_grad():
        out = model(images)
        logits = out[0] if isinstance(out, (list, tuple)) else out
        print("[sanity] images:", images.shape, "min/max:", float(images.min()), float(images.max()))
        print("[sanity] labels:", labels[:10].detach().cpu().tolist())
        print("[sanity] logits:", logits.shape, "nan?", torch.isnan(logits).any().item())
        print("[sanity] label min/max:", int(labels.min()), int(labels.max()))
        pred = logits.argmax(1)
        acc = (pred.cpu() == labels.cpu()).float().mean().item()
        print("[sanity] clean top1 acc on this batch:", acc)

    attack.train(data_loader)

# =========================================================
# 主入口（Windows 多进程必须）
# =========================================================
if __name__ == '__main__':
    print(torch.version.cuda)
    print(torch.cuda.is_available())
    multiprocessing.freeze_support()
    main()
