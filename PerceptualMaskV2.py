import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PerceptualMask(nn.Module):
    """
    PerceptualMask (Aligned for FD-GE):
    1) 空间域：边缘密度 + 纹理复杂度 + (可选) 梯度敏感 => M_spatial ∈ [0,1]
    2) 频域对齐：用 DCT 基函数平方投影，把 M_spatial 对齐到 block-DCT 频域门控 M_freq
       - M_freq 只做幅度门控，不改变 FD-GE 的方向本体
    输出:
      - 默认返回 M_spatial: (B,1,H,W)
      - return_freq=True 时返回 (M_spatial, M_freq): M_freq 形状同 (B,1,H,W)（block-DCT排布）
    """
    def __init__(self,
                 edge_w: float = 1.0,
                 tex_w: float = 1.2,
                 grad_w: float = 0.6,
                 pool_ks: int = 7,
                 blur_ks: int = 15,
                 blur_sigma: float = 3.0,
                 temperature: float = 8.0,
                 thresh: float = 0.35,
                 # ---- FD-GE 对齐相关 ----
                 block: int = 8,
                 alpha_floor: float = 0.20,          # 门控保底：避免关键频点被压到0
                 keep_energy: bool = True,           # 让门控后的平均幅度保持一致，减少ASR掉点风险
                 pad_mode: str = "reflect"):         # 图像尺寸非block倍数时的padding方式
        super().__init__()
        self.edge_w = edge_w
        self.tex_w = tex_w
        self.grad_w = grad_w
        self.pool_ks = pool_ks
        self.temperature = temperature
        self.thresh = thresh

        self.blur_ks = int(blur_ks)
        self.blur_sigma = float(blur_sigma)
        self._gauss = None

        self.block = int(block)
        self.alpha_floor = float(alpha_floor)
        self.keep_energy = bool(keep_energy)
        self.pad_mode = str(pad_mode)

        # ---- Sobel & Laplacian ----
        sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32)
        sobel_y = sobel_x.t()
        lap = torch.tensor([[0,1,0],[1,-4,1],[0,1,0]], dtype=torch.float32)

        self.register_buffer("_sobel_x", sobel_x.view(1,1,3,3))
        self.register_buffer("_sobel_y", sobel_y.view(1,1,3,3))
        self.register_buffer("_lap",     lap.view(1,1,3,3))

        # ---- DCT 基函数平方缓存（按 device/dtype 生成）----
        self._phi2 = None   # shape: (K,K,K,K) for (u,v,x,y)

    @staticmethod
    def _minmax_norm(x, eps=1e-6):
        B = x.size(0)
        x_flat = x.view(B, -1)
        xmin = x_flat.min(dim=1, keepdim=True).values
        xmax = x_flat.max(dim=1, keepdim=True).values
        out = (x_flat - xmin) / (xmax - xmin + eps)
        return out.view_as(x)

    def _depthwise(self, x, k):
        B,C,H,W = x.shape
        w = k.expand(C,1,k.size(-2),k.size(-1))
        return F.conv2d(x, w, padding=k.size(-1)//2, groups=C)

    def _gauss_kernel(self, k=15, sigma=3.0, device=None, dtype=torch.float32):
        c = (k - 1) / 2
        ax = torch.arange(k, device=device, dtype=dtype) - c
        xx = ax.view(-1,1).expand(k,k)
        yy = ax.view(1,-1).expand(k,k)
        ker = torch.exp(-(xx**2 + yy**2) / (2*sigma*sigma))
        ker = ker / ker.sum()
        return ker

    def _blur(self, x):
        if (self._gauss is None
            or self._gauss.device != x.device
            or self._gauss.dtype  != x.dtype
            or self._gauss.size(-1) != self.blur_ks):
            g = self._gauss_kernel(self.blur_ks, self.blur_sigma,
                                   device=x.device, dtype=x.dtype)
            self._gauss = g.view(1,1,self.blur_ks,self.blur_ks)
        k = self._gauss
        return F.conv2d(x, k.expand(x.size(1),1,k.size(-2),k.size(-1)),
                        padding=self.blur_ks//2, groups=x.size(1))

    # ---------------------- FD 对齐：DCT 基函数平方投影 ----------------------
    def _get_phi2(self, device, dtype):
        """
        生成正交 DCT-II 的基函数平方表 phi2[u,v,x,y] = phi_u(x)^2 * phi_v(y)^2
        K=self.block
        """
        K = self.block
        if (self._phi2 is not None
            and self._phi2.device == device
            and self._phi2.dtype == dtype
            and self._phi2.size(0) == K):
            return self._phi2

        # phi_u(x) = alpha(u)*cos(pi*(2x+1)*u/(2K))
        x = torch.arange(K, device=device, dtype=dtype).view(1, K)  # (1,K)
        u = torch.arange(K, device=device, dtype=dtype).view(K, 1)  # (K,1)

        alpha = torch.ones((K,1), device=device, dtype=dtype) * math.sqrt(2.0 / K)
        alpha[0] = math.sqrt(1.0 / K)

        phi_ux = alpha * torch.cos(math.pi * (2.0 * x + 1.0) * u / (2.0 * K))  # (K,K)
        phi2_ux = phi_ux.pow(2)  # (K,K)

        # phi2[u,v,x,y] = phi2_ux[u,x] * phi2_ux[v,y]
        # => shape (K,K,K,K)
        phi2 = phi2_ux[:, None, :, None] * phi2_ux[None, :, None, :]
        self._phi2 = phi2  # cache
        return phi2

    def _pad_to_block(self, M):
        """把 (B,1,H,W) pad 到 block 的整数倍，返回 pad 后和原始 H,W。"""
        B, _, H, W = M.shape
        K = self.block
        pad_h = (K - H % K) % K
        pad_w = (K - W % K) % K
        if pad_h == 0 and pad_w == 0:
            return M, H, W
        # pad 顺序: (left,right,top,bottom)
        M_pad = F.pad(M, (0, pad_w, 0, pad_h), mode=self.pad_mode)
        return M_pad, H, W

    def project_spatial_to_freq_gate(self, M_spatial: torch.Tensor) -> torch.Tensor:
        """
        将空间掩膜 M_spatial 投影到 block-DCT 频域门控 M_freq
        输出 M_freq: (B,1,H,W)（与 block-DCT 系数排布对齐）
        """
        assert M_spatial.dim() == 4 and M_spatial.size(1) == 1, "M_spatial should be (B,1,H,W)"
        device, dtype = M_spatial.device, M_spatial.dtype
        K = self.block
        phi2 = self._get_phi2(device, dtype)  # (K,K,K,K)

        M_pad, H0, W0 = self._pad_to_block(M_spatial)
        B, _, Hp, Wp = M_pad.shape
        Hb, Wb = Hp // K, Wp // K
        L = Hb * Wb

        # unfold 成 block: (B, K*K, L) -> (B, L, K, K)
        blocks = F.unfold(M_pad, kernel_size=K, stride=K)  # (B, K*K, L)
        blocks = blocks.transpose(1, 2).contiguous().view(B, L, K, K)  # (B,L,K,K)

        # 投影：M_F[block,u,v] = sum_{x,y} M(x,y)*phi2[u,v,x,y] / sum phi2
        denom = phi2.sum(dim=(2,3)).clamp_min(1e-12)  # (K,K)
        MF = torch.einsum("blxy,uvxy->bluv", blocks, phi2) / denom  # (B,L,K,K)

        # 归一化到 [0,1]（逐样本），再做保底
        MF = MF.view(B, -1)
        MF = (MF - MF.min(dim=1, keepdim=True).values) / (MF.max(dim=1, keepdim=True).values - MF.min(dim=1, keepdim=True).values + 1e-6)
        MF = MF.view(B, L, K, K)

        # 门控保底：避免把有效频点压死（不伤 FD-GE）
        a = self.alpha_floor
        MF = a + (1.0 - a) * MF

        # keep_energy：让门控整体平均幅度保持一致，减少攻击强度掉点
        if self.keep_energy:
            mean = MF.mean(dim=(1,2,3), keepdim=True).clamp_min(1e-6)
            MF = MF / mean

        # fold 回 (B,1,Hp,Wp) 的 block-DCT 排布
        MF = MF.view(B, Hb, Wb, K, K).permute(0, 3, 1, 4, 2).contiguous()  # (B,K,Hb,K,Wb)
        MF = MF.view(B, 1, Hp, Wp)  # (B,1,Hp,Wp)

        # 裁剪回原尺寸
        MF = MF[:, :, :H0, :W0].clamp(0.0, 10.0)  # 上限给大一点，因 keep_energy 可能 >1
        return MF

    # ---------------------- 主 forward ----------------------
    def forward(self, x01: torch.Tensor, grad_est: torch.Tensor = None, return_freq: bool = False):
        """
        x01: (B,3,H,W) in [0,1]
        grad_est: (B,3,H,W) 或 (B,1,H,W)，可选（来自你的梯度编辑估计）
        return_freq: True -> 返回 (M_spatial, M_freq)
        """
        B, C, H, W = x01.shape
        x = x01

        # --- Edge: Sobel ---
        gx = self._depthwise(x, self._sobel_x.to(x.device))
        gy = self._depthwise(x, self._sobel_y.to(x.device))
        edge = torch.sqrt(gx*gx + gy*gy + 1e-12).mean(1, keepdim=True)
        edge = self._minmax_norm(edge)

        # --- Texture: Laplacian abs + pooling ---
        lap = self._depthwise(x, self._lap.to(x.device)).abs()
        tex = lap.mean(1, keepdim=True)
        if self.pool_ks > 1:
            tex = F.avg_pool2d(tex, kernel_size=self.pool_ks, stride=1, padding=self.pool_ks//2)
        tex = self._minmax_norm(tex)

        # --- Grad sensitivity ---
        if grad_est is not None:
            if grad_est.size(1) != 1:
                gmag = grad_est.abs().mean(1, keepdim=True)
            else:
                gmag = grad_est.abs()
            gmag = self._minmax_norm(gmag)
        else:
            gmag = torch.zeros_like(edge)

        # --- fuse ---
        P = self.edge_w * edge + self.tex_w * tex + self.grad_w * gmag
        P = self._minmax_norm(P)

        # --- threshold + smooth ---
        M = torch.sigmoid(self.temperature * (P - self.thresh))  # (B,1,H,W)
        M = self._blur(M).clamp(0.0, 1.0)

        if not return_freq:
            return M

        # --- FD 对齐：空间掩膜 -> 频域门控 ---
        M_freq = self.project_spatial_to_freq_gate(M)
        return M, M_freq


# ---------------------- 你在 FD-GE 外层怎么用（核心：不改方向，只改幅度）----------------------
@torch.no_grad()
def gate_fdge_direction(direction_F: torch.Tensor,
                        M_freq: torch.Tensor,
                        eps: float,
                        p: int = 2,
                        renorm: bool = True):
    """
    direction_F: (B,C,H,W) 频域方向（比如 sign(g_F) 或归一化 g_F）
    M_freq:      (B,1,H,W) 频域门控（上面模块输出）
    eps:         扰动预算尺度
    p:           归一化的 p 范数（2 或 1 常用）
    renorm:      True -> 保持整体预算，避免门控导致强度变弱

    返回 ΔF: (B,C,H,W)
    """
    # 只做幅度门控，不改变方向形状
    gated = direction_F * M_freq

    if not renorm:
        return eps * gated

    B = gated.size(0)
    flat = gated.view(B, -1)
    if p == 2:
        n = torch.norm(flat, p=2, dim=1, keepdim=True).clamp_min(1e-12)
    else:
        n = torch.norm(flat, p=1, dim=1, keepdim=True).clamp_min(1e-12)

    flat = flat / n
    return eps * flat.view_as(gated)
