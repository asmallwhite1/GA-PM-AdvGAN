import torch.nn as nn
import torch
import numpy as np
import models
import torch.nn.functional as F
import torchvision
import os
from torch.autograd import Variable as V
from dct import *
from tqdm import tqdm
from PIL import Image
from torchvision import transforms as T
from Normalize import Normalize, TfNormalize
from loader import ImageNet
import argparse
from torch.utils.data import DataLoader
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

# ✅ 引入你刚刚创建好的感知掩膜模块
# 假设你保存为 perceptual_mask.py，类名 PerceptualMask
from PerceptualMaskV2 import PerceptualMask

input_csv = './dataset/images.csv'
input_dir = './dataset/images'
FINAL_RESULTS_FILE = "GE-finalResultold.txt"


def get_model(net_name, model_dir):
    """Load converted model"""
    model_path = os.path.join(model_dir, net_name + '.npy')

    if net_name == 'tf_inception_v3':
        net = tf_inception_v3
    elif net_name == 'tf_inception_v4':
        net = tf_inception_v4
    elif net_name == 'tf_resnet_v2_50':
        net = tf_resnet_v2_50
    elif net_name == 'tf_resnet_v2_101':
        net = tf_resnet_v2_101
    elif net_name == 'tf_resnet_v2_152':
        net = tf_resnet_v2_152
    elif net_name == 'tf_inc_res_v2':
        net = tf_inc_res_v2
    elif net_name == 'tf_adv_inception_v3':
        net = tf_adv_inception_v3
    elif net_name == 'tf_ens3_adv_inc_v3':
        net = tf_ens3_adv_inc_v3
    elif net_name == 'tf_ens4_adv_inc_v3':
        net = tf_ens4_adv_inc_v3
    elif net_name == 'tf_ens_adv_inc_res_v2':
        net = tf_ens_adv_inc_res_v2
    else:
        print('Wrong model name!')

    model = nn.Sequential(
        TfNormalize('tensorflow'),
        net.KitModel(model_path).eval().cuda(),
    )
    return model


batch_size = 10

from verifier import verify

# custom weights initialization called on netG and netD
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)


class AdvGAN_Attack:
    def __init__(self,
                 device,
                 model,
                 model_num_labels,
                 image_nc,
                 box_min,
                 box_max,
                 save_path='./models_advGan/',
                 adv_lambda=10,
                 N=10,
                 epochs=60,
                 change_thres=[10, 20, 30, 40, 50],
                 d_ranges=[1, 1, 1, 1, 1],
                 g_ranges=[1, 1, 1, 1, 1],
                 g_lrs=[0.0001, 0.0001, 0.0001, 0.00001, 0.00001],
                 d_lrs=[0.0001, 0.0001, 0.0001, 0.00001, 0.00001],
                 rho=0.5,
                 sigma=16,
                 exp_name='exp0',
                 pert_lambda=1,
                 # ✅ 感知门控超参（可以不改，先用默认）
                 perc_alpha_floor=0.20,
                 perc_keep_energy=True,
                 ):
        output_nc = image_nc
        self.device = device
        self.model_num_labels = model_num_labels
        self.model = model
        self.input_nc = image_nc
        self.output_nc = output_nc
        self.box_min = box_min
        self.box_max = box_max

        self.gen_input_nc = image_nc
        self.netG = models.Generator(self.gen_input_nc, image_nc).to(device)
        self.netDisc = models.Discriminator(image_nc).to(device)

        # initialize all weights
        self.netG.apply(weights_init)
        self.netDisc.apply(weights_init)

        # initialize optimizers
        self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=0.001)
        self.optimizer_D = torch.optim.Adam(self.netDisc.parameters(), lr=0.001)

        self.save_path = save_path
        self.adv_lambda = adv_lambda
        self.epochs = epochs
        self.change_thres = change_thres
        self.d_ranges = [1] + d_ranges
        self.g_ranges = [1] + g_ranges
        self.d_lrs = [0.001] + d_lrs
        self.g_lrs = [0.001] + g_lrs
        self.N = N
        self.rho = rho
        self.sigma = sigma
        self.exp_name = exp_name
        self.pert_lambda = pert_lambda

        # ✅ 感知门控模块（eval即可，不参与训练）
        self.perc_gate = PerceptualMask(
            alpha_floor=perc_alpha_floor,
            keep_energy=perc_keep_energy,
        ).to(device).eval()

        self.perc_alpha_floor = float(perc_alpha_floor)
        self.perc_keep_energy = bool(perc_keep_energy)

        if not os.path.exists(save_path):
            os.makedirs(save_path)

    @staticmethod
    def _minmax_norm(x, eps=1e-6):
        B = x.size(0)
        xf = x.view(B, -1)
        xmin = xf.min(dim=1, keepdim=True).values
        xmax = xf.max(dim=1, keepdim=True).values
        return ((xf - xmin) / (xmax - xmin + eps)).view_as(x)

    def build_freq_gate_global_dct(self, M_spatial_1ch: torch.Tensor) -> torch.Tensor:
        """
        将空间掩膜 M_spatial 对齐到你当前 dct_2d 的全图频域坐标，得到 M_freq
        M_spatial_1ch: (B,1,H,W)
        返回 M_freq: (B,1,H,W)
        """
        # 扩为3通道做DCT（保证和 dct_2d 的输入一致）
        M3 = M_spatial_1ch.expand(-1, 3, -1, -1)
        MF3 = dct_2d(M3)
        MF = MF3.abs().mean(1, keepdim=True)  # (B,1,H,W)
        MF = self._minmax_norm(MF)

        # 保底：避免关键频点被压死
        a = self.perc_alpha_floor
        MF = a + (1.0 - a) * MF

        # 保持平均幅度，减少ASR掉点
        if self.perc_keep_energy:
            MF = MF / MF.mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)

        return MF

    def train_batch(self, x, labels):
        # optimize D
        for i in range(self.d_ranges[self.idx]):
            perturbation = self.netG(x)[:, :, :-1, :-1]

            # add a clipping trick
            adv_images = torch.clamp(perturbation, -16.0 / 255, 16.0 / 255) + x
            adv_images = torch.clamp(adv_images, self.box_min, self.box_max)

            self.optimizer_D.zero_grad()
            pred_real = self.netDisc(x)
            loss_D_real = F.mse_loss(pred_real, torch.ones_like(pred_real, device=self.device))
            loss_D_real.backward()

            pred_fake = self.netDisc(adv_images.detach())
            loss_D_fake = F.mse_loss(pred_fake, torch.zeros_like(pred_fake, device=self.device))
            loss_D_fake.backward()
            loss_D_GAN = loss_D_fake + loss_D_real
            self.optimizer_D.step()

        # optimize G
        for i in range(self.g_ranges[self.idx]):
            self.optimizer_G.zero_grad()

            # cal G's loss in GAN
            pred_fake = self.netDisc(adv_images)
            loss_G_fake = F.mse_loss(pred_fake, torch.ones_like(pred_fake, device=self.device))
            loss_G_fake.backward(retain_graph=True)

            # calculate perturbation norm
            loss_perturb = torch.mean(torch.norm(perturbation.reshape(perturbation.shape[0], -1), 2, dim=1))

            adv_images_copy = adv_images.clone()
            G = 0
            N = self.N
            rho = self.rho
            image_width = adv_images_copy.size(-1)  # ✅ 不写死299
            sigma = self.sigma

            # ✅ 先算空间掩膜 + 频域对齐门控（不参与反传）
            with torch.no_grad():
                # 这里保证输入在[0,1]，避免掩膜计算不稳定
                M_spatial = self.perc_gate(adv_images_copy.clamp(0, 1), grad_est=None, return_freq=False)  # (B,1,H,W)
                M_freq = self.build_freq_gate_global_dct(M_spatial)  # (B,1,H,W)

            for n in range(N):
                gauss = torch.randn(adv_images_copy.size()[0], 3, image_width, image_width, device=self.device) * (sigma / 255)

                adv_images_copy_dct = dct_2d(adv_images_copy + gauss)

                # ✅ 原随机频域缩放，形状对齐 adv_images_copy_dct
                rand_mask = (torch.rand_like(adv_images_copy_dct) * 2 * rho + (1 - rho))

                # ✅ 感知门控：只在允许频率上施加缩放，否则mask=1
                gate = M_freq.expand_as(rand_mask)
                mask = 1.0 + (rand_mask - 1.0) * gate

                adv_images_copy_idct = idct_2d(adv_images_copy_dct * mask)
                adv_images_copy_idct = V(adv_images_copy_idct, requires_grad=True)

                output_v3 = self.model(adv_images_copy_idct)
                loss = F.cross_entropy(output_v3, labels)
                loss.backward()
                G += adv_images_copy_idct.grad.data

            G = G / N

            # ✅ 不改变FD-GE方向本体：仍用 sign(G)
            G_dir = G.sign()

            # ✅ 可选：空间掩膜做步长加权（只影响幅度分配，不改方向符号）
            G_dir = G_dir * M_spatial.expand_as(G_dir)

            loss_adv = -torch.sum(adv_images * G_dir) / adv_images.shape[0]

            # perturbation rate
            diff_transformed = adv_images - x
            squ_perturb_transformed = (((diff_transformed) ** 2).sum() / np.prod(adv_images.shape))
            abs_perturb_transformed = ((abs(diff_transformed)).sum() / np.prod(adv_images.shape))

            diff = (adv_images - x) * 255
            squ_perturb = (((diff) ** 2).sum() / np.prod(adv_images.shape))
            abs_perturb = ((abs(diff)).sum() / np.prod(adv_images.shape))

            adv_lambda = self.adv_lambda
            pert_lambda = self.pert_lambda

            loss_G = adv_lambda * loss_adv + pert_lambda * loss_perturb
            loss_G.backward()
            self.optimizer_G.step()

            adv_images = adv_images.detach().requires_grad_(True)
            perturbation = perturbation.detach().requires_grad_(True)

        return (loss_D_GAN.item(), loss_G_fake.item(), loss_perturb.item(), loss_adv.item(),
                squ_perturb.item(), abs_perturb.item(), squ_perturb_transformed.item(), abs_perturb_transformed.item())

    def train(self, train_dataloader):
        epochs = self.epochs
        self.idx = 0
        for epoch in range(1, epochs + 1):

            if epoch > self.change_thres[self.idx]:
                if self.idx < len(self.change_thres) - 1:
                    self.idx += 1

            self.optimizer_G = torch.optim.Adam(self.netG.parameters(), lr=self.g_lrs[self.idx])
            self.optimizer_D = torch.optim.Adam(self.netDisc.parameters(), lr=self.d_lrs[self.idx])

            loss_D_sum = 0
            loss_G_fake_sum = 0
            loss_perturb_sum = 0
            loss_adv_sum = 0
            squ_perturb_sum = 0
            abs_perturb_sum = 0
            squ_perturb_transformed_sum = 0
            abs_perturb_transformed_sum = 0

            for i, data in enumerate(train_dataloader, start=0):
                images, _, labels = data
                images, labels = images.to(self.device), labels.to(self.device)

                (loss_D_batch, loss_G_fake_batch, loss_perturb_batch, loss_adv_batch,
                 squ_perturb_batch, abs_perturb_batch, squ_perturb_transformed_batch, abs_perturb_transformed_batch) = \
                    self.train_batch(images, labels)

                loss_D_sum += loss_D_batch
                loss_G_fake_sum += loss_G_fake_batch
                loss_perturb_sum += loss_perturb_batch
                loss_adv_sum += loss_adv_batch
                squ_perturb_transformed_sum += squ_perturb_transformed_batch
                abs_perturb_transformed_sum += abs_perturb_transformed_batch
                squ_perturb_sum += squ_perturb_batch
                abs_perturb_sum += abs_perturb_batch

            num_batch = len(train_dataloader)
            print("epoch %d:\n"
                  "loss_D: %.4f, loss_G_fake: %.4f,\
             \nloss_perturb: %.4f, loss_adv: %.4f, \n"
                  "squ_perturb: %.4f, abs_perturb: %.4f, \n"
                  "squ_perturb_transformed_sum: %.4f, abs_perturb_transformed_sum: %.4f, \n" %
                  (epoch, loss_D_sum / num_batch, loss_G_fake_sum / num_batch,
                   loss_perturb_sum / num_batch, loss_adv_sum / num_batch,
                   squ_perturb_sum / num_batch, abs_perturb_sum / num_batch,
                   squ_perturb_transformed_sum / num_batch, abs_perturb_transformed_sum / num_batch))

            # save generator
            if epoch % 20 == 0:
                if not os.path.exists(self.save_path + 'saved_model/'):
                    os.makedirs(self.save_path + 'saved_model/')
                netG_file_name = self.save_path + 'saved_model/netG_epoch_' + str(epoch) + '.pth'
                torch.save(self.netG.state_dict(), netG_file_name)

            # 最后一轮保存报告（你这里引用了不存在的属性，我保持原样但做安全处理）
            if epoch == epochs:
                final_info = f"""
                            训练完成报告
                            ================
                            实验名称: {self.exp_name}
                            目标模型: {str(self.model)}
                            训练轮数: {epochs}
                            最终损失:
                                - 判别器损失 (loss_D): {loss_D_sum / num_batch:.4f}
                                - 生成器判别损失 (loss_G_fake): {loss_G_fake_sum / num_batch:.4f}
                                - 扰动损失 (loss_perturb): {loss_perturb_sum / num_batch:.4f}
                            配置参数:
                                - adv_lambda: {self.adv_lambda}
                                - pert_lambda: {self.pert_lambda}
                                - rho: {self.rho}
                                - N: {self.N}, sigma: {self.sigma}
                            """
                with open(FINAL_RESULTS_FILE, "a", encoding="utf-8") as f:
                    f.write(final_info + "\n")
                    f.write("=" * 50 + "\n")

            if epoch % 20 == 0:
                self.save(train_dataloader)
                model_names = ['tf_inception_v3', 'tf_inception_v4', 'tf_inc_res_v2',
                               'tf_resnet_v2_50', 'tf_resnet_v2_101', 'tf_resnet_v2_152',
                               'tf_ens3_adv_inc_v3', 'tf_ens4_adv_inc_v3', 'tf_ens_adv_inc_res_v2']
                models_path = './models/'
                for model_name in model_names:
                    verify(
                        model_name=model_name,
                        model_dir=models_path,
                        adv_dir=self.save_path,
                        clean_dir=input_dir,
                        input_csv=input_csv,
                        epoch=epoch,
                        log_file=FINAL_RESULTS_FILE,
                    )

    def generate(self, x):
        perturbation = self.netG(x)[:, :, :-1, :-1]
        adv_images = torch.clamp(perturbation, -16.0 / 255, 16.0 / 255) + x
        adv_images = torch.clamp(adv_images, self.box_min, self.box_max)
        return adv_images

    def save_image(self, images, names, output_dir):
        for i, name in enumerate(names):
            img = Image.fromarray(images[i].astype('uint8'))
            img.save(output_dir + name)

    def save(self, data_loader):
        for images, images_ID, gt_cpu in tqdm(data_loader):
            images = images.cuda()
            adv_img = self.generate(images)
            adv_img_np = adv_img.detach().cpu().numpy()
            adv_img_np = np.transpose(adv_img_np, (0, 2, 3, 1)) * 255
            self.save_image(adv_img_np, images_ID, self.save_path)
