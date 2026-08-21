"""
- CCM: Parametrized Newton-Schulz Inverse Proxy (K=3)
- CRM: ReLU + GAT-driven Residual Graph Correction
- WUM: shared residual proxy of D + Dropout(0.5) + skip
        W_f^t = W_f + A^t B^t   (LoRA on the residual map, not on W)
        W^{t+1} = W^t - η^t (f1 + f3 + λ · residual)
- MUM: φ^{t+1} = φ^t + ρ^t(PP^T - I)
- Loss: ‖X-Wf(X)‖² + ε·‖EO-I‖², ε=max(0, 1-epoch/total)
- 所有超参数 (α,γ,β,μ,ρ,η) 可学习
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. 求逆代理: Parametrized Newton-Schulz
# ==========================================

class Parametrized_NewtonSchulz(nn.Module):
    """
    论文公式 (4): O_{k+1} = O_k Λ_k (2I - E O_k), K=3
    Λ_k = diag(λ_k) 为可学习松弛矩阵
    """
    def __init__(self, c, K=3):
        super().__init__()
        self.K = K
        self.alpha = nn.Parameter(torch.tensor(0.01))
        self.Lambda = nn.Parameter(torch.ones(K, c))

    def forward(self, E):
        I = torch.eye(E.size(0), device=E.device)
        O = self.alpha * I
        for k in range(self.K):
            Lambda_k = torch.diag(self.Lambda[k])
            O = O @ Lambda_k @ (2 * I - E @ O)
        return O


# ==========================================
# 2. GAT 残差图修正模块
# ==========================================

class SparseGAT(nn.Module):

    def __init__(self, k, knn_k=5):
        super().__init__()
        self.W_g = nn.Parameter(torch.randn(k, k) * 0.01)
        self.v = nn.Parameter(torch.randn(2 * k) * 0.01)
        self.knn_k = knn_k

    def forward(self, f_X):
        k, n = f_X.shape
        s = min(self.knn_k, n - 1)
        device = f_X.device

        h = self.W_g @ f_X  # (k, n)

        h_t = h.t()  # (n, k)
        dist = torch.cdist(h_t, h_t, p=2)  # (n, n)
        _, neighbors = dist.topk(s + 1, dim=1, largest=False)
        neighbors = neighbors[:, 1:]  # (n, s)

        h_i = h.unsqueeze(2).expand(-1, -1, s)  # (k, n, s)
        h_j = h[:, neighbors]  # (k, n, s)
        concat = torch.cat([h_i, h_j], dim=0)  # (2k, n, s)
        scores = F.relu(torch.einsum('d, dns -> ns', self.v, concat))  # (n, s)
        scores = F.softmax(scores, dim=1)  # (n, s)

        A_GAT = torch.zeros(n, n, device=device)
        row_idx = torch.arange(n, device=device).unsqueeze(1).expand(-1, s)
        A_GAT[row_idx, neighbors] = scores

        A_GAT = (A_GAT + A_GAT.t()) / 2

        D_GAT = torch.diag(A_GAT.sum(dim=1))
        L_GAT = D_GAT - A_GAT

        return L_GAT


class WUM_Module(nn.Module):
    def __init__(self, d, k, num_blocks, rank=1, full_rank_wf=False):
        super().__init__()
        self.dm = d * k
        self.rank = max(1, int(rank))
        self.full_rank_wf = full_rank_wf
        self.dropout = nn.Dropout(p=0.5)

        if full_rank_wf:
            self.fc = nn.Linear(self.dm, self.dm, bias=False)
        else:
            # W_f v = W_up (W_down v); W_up zero-init so residual starts as W
            self.W_down = nn.Parameter(torch.randn(self.rank, self.dm) * 0.01)
            self.W_up = nn.Parameter(torch.zeros(self.dm, self.rank))

        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()
        for _ in range(num_blocks):
            self.lora_A.append(nn.Parameter(torch.zeros(self.dm, self.rank)))
            self.lora_B.append(nn.Parameter(torch.randn(self.rank, self.dm) * 0.01))

    def _shared_map(self, v):
        if self.full_rank_wf:
            return self.fc(v)
        return self.W_up @ (self.W_down @ v)

    def forward(self, W, t):
        v = W.reshape(-1)
        y = self._shared_map(v) + self.lora_A[t] @ (self.lora_B[t] @ v)
        y = self.dropout(y).view_as(W)
        return y + W


class Head(nn.Module):
    def __init__(self, d, k, c):
        super().__init__()
        self.c = c
        self.w_init = nn.Parameter(torch.randn(d, k))
        self.n_encoder = nn.Linear(d, c)

    def forward(self, x):
        device = x.device
        I = torch.eye(self.c, device=device)
        fi = torch.eye(self.c, device=device)
        n = torch.relu(self.n_encoder(x.t())).t()
        return self.w_init, fi, n, I


# ==========================================
# 4. 主模型: MCUFS-NN
# ==========================================

class MCUFS_NN(nn.Module):
    def __init__(self, d, k, c, total_epochs=50, diag_step=False, tau_shared=False,
                 lora_gamma=10, lora_rank=None, full_rank_wf=False):
        super().__init__()
        self.d = d
        self.k = k
        self.c = c
        self.num_blocks = 4
        self.total_epochs = total_epochs
        self.diag_step = diag_step
        self.tau_shared = tau_shared

        if lora_rank is None or lora_rank <= 0:
            lora_rank = max(1, math.ceil(min(d, k) * lora_gamma / 100))
        self.lora_rank = lora_rank

        self.head = Head(d, k, c)
        self.wum = WUM_Module(
            d, k, num_blocks=self.num_blocks,
            rank=lora_rank, full_rank_wf=full_rank_wf,
        )
        self.inv_net = Parametrized_NewtonSchulz(c, K=3)
        self.gat = SparseGAT(k)

        self.nd = nn.Parameter(torch.tensor(0.01))
        self.beta = nn.Parameter(torch.tensor(0.01))
        self.gama = nn.Parameter(torch.tensor(0.01))
        self.alpha = nn.Parameter(torch.tensor(0.1))

        if diag_step:
            self.miu = nn.ParameterList([nn.Parameter(torch.ones(c) * 1e-4) for _ in range(self.num_blocks)])
        else:
            self.miu = nn.ParameterList([nn.Parameter(torch.tensor(1e-4)) for _ in range(self.num_blocks)])
        self.ro = nn.ParameterList([nn.Parameter(torch.tensor(2e-4)) for _ in range(self.num_blocks)])
        self.eta = nn.ParameterList([nn.Parameter(torch.tensor(1e-3)) for _ in range(self.num_blocks)])

        if tau_shared:
            self.tau = nn.Parameter(torch.tensor(0.1))
        else:
            self.tau = nn.ParameterList([nn.Parameter(torch.tensor(0.1)) for _ in range(self.num_blocks)])

        self.current_epoch = 0

        # kept so old two-stage scripts that query this flag do not crash
        self.lora_injected = True
        self._lora_adapters = []

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def enable_lora(self, lora_gamma=10, rank=None):
        del lora_gamma, rank
        print(
            f"[MCUFS-NN] LoRA is on WUM residual map W_f "
            f"(rank={self.lora_rank}), not on W. Single-stage unrolling."
        )

    def forward(self, x, L):
        """
        x: (d, n) 特征矩阵
        L: (n, n) 静态拉普拉斯矩阵
        """
        w_base, fi, n, I = self.head(x)
        nnt_inv = torch.zeros_like(I, device=x.device)
        nnt = torch.zeros_like(I, device=x.device)

        f_X_init = torch.tanh(w_base.t() @ x)  # (k, n)
        L_GAT = self.gat(f_X_init)

        for t in range(self.num_blocks):
            w = w_base

            f_x = torch.tanh(w.t() @ x)
            f_x_grad = 1 - f_x ** 2
            nnt = n @ n.t()
            nnt_inv = self.inv_net(nnt)
            m = (f_x @ n.t()) @ nnt_inv

            tau_t = self.tau if self.tau_shared else self.tau[t]
            L_hybrid = L + tau_t * L_GAT

            n_grad = (-2 * self.beta * (m.t() @ f_x)
                      + 2 * self.beta * ((m.t() @ m) @ n)
                      + 2 * self.gama * (n @ L_hybrid)
                      + 2 * (fi @ n)
                      + 2 * self.alpha * ((nnt - I) @ n))
            miu_t = self.miu[t]
            if self.diag_step:
                n = n - miu_t.unsqueeze(1) * n_grad
            else:
                n = n - miu_t * n_grad
            n = torch.relu(n)

            fi_grad = (n @ n.t()) - I
            fi = fi + self.ro[t] * fi_grad

            h_w = x - (w @ f_x)
            grad_w1 = -2 * (h_w @ f_x.t())
            grad_w2 = -2 * x @ ((w.t() @ h_w) * f_x_grad).t()
            grad_w3 = 2 * self.beta * x @ ((f_x - m @ n) * f_x_grad).t()
            reg_term = 2 * self.nd * self.wum(w, t)
            w_grad = reg_term + grad_w1 + grad_w2 + grad_w3
            w_base = w_base - self.eta[t] * w_grad

        recon_loss = torch.norm(x - w_base @ torch.tanh(w_base.t() @ x), p='fro') ** 2
        epsilon = max(0.0, 1.0 - self.current_epoch / max(self.total_epochs, 1))
        inv_loss = epsilon * self.alpha * torch.norm((nnt @ nnt_inv) - I, p='fro') ** 2

        loss = recon_loss + inv_loss
        return w_base, loss
