import torch
import torch.nn as nn
import torch.nn.functional as F


class Parametrized_NewtonSchulz(nn.Module):
    def __init__(self, c, K=3, eps=1e-8):
        super().__init__()
        self.K = K
        self.eps = eps
        self.Lambda = nn.Parameter(torch.ones(K, c))

    def forward(self, E):
        I = torch.eye(E.size(0), device=E.device, dtype=E.dtype)
        O = E.t() / (torch.norm(E, p="fro") ** 2 + self.eps)

        for k in range(self.K):
            Lambda_k = torch.diag(self.Lambda[k])
            O = O @ Lambda_k @ (2 * I - E @ O)

        return O


class SparseGAT(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.W_g = nn.Parameter(torch.randn(k, k) * 0.01)
        self.v = nn.Parameter(torch.randn(2 * k) * 0.01)

    def forward(self, f_X, neighbors):
        k, n = f_X.shape
        s = neighbors.size(1)
        device = f_X.device

        h = self.W_g @ f_X
        h_i = h.unsqueeze(2).expand(-1, -1, s)
        h_j = h[:, neighbors]
        concat = torch.cat([h_i, h_j], dim=0)

        scores = F.relu(torch.einsum("d,dns->ns", self.v, concat))
        scores = F.softmax(scores, dim=1)

        A_GAT = torch.zeros(n, n, device=device, dtype=f_X.dtype)
        row_idx = torch.arange(n, device=device).unsqueeze(1).expand(-1, s)
        A_GAT[row_idx, neighbors] = scores

        C_GAT = torch.diag(A_GAT.sum(dim=1))
        L_GAT = C_GAT - A_GAT

        return L_GAT


class WUM_Module(nn.Module):
    def __init__(self, d, k, num_blocks=4, rank=2):
        super().__init__()
        self.dm = d * k
        self.rank = rank
        self.dropout = nn.Dropout(p=0.5)

        self.W_f = nn.Linear(self.dm, self.dm, bias=False)

        self.lora_A = nn.ParameterList([
            nn.Parameter(torch.zeros(self.dm, self.rank))
            for _ in range(num_blocks)
        ])

        self.lora_B = nn.ParameterList([
            nn.Parameter(torch.randn(self.rank, self.dm) * 0.01)
            for _ in range(num_blocks)
        ])

    def forward(self, W, t):
        v = W.reshape(-1)
        y = self.W_f(v) + self.lora_A[t] @ (self.lora_B[t] @ v)
        y = self.dropout(y).view_as(W)
        return y + W


class Head(nn.Module):
    def __init__(self, d, k, c):
        super().__init__()
        self.c = c
        self.w_init = nn.Parameter(torch.randn(d, k))
        self.p_encoder = nn.Linear(d, c)

    def forward(self, x):
        I = torch.eye(self.c, device=x.device, dtype=x.dtype)
        varphi = torch.eye(self.c, device=x.device, dtype=x.dtype)
        P = torch.relu(self.p_encoder(x.t())).t()
        return self.w_init, varphi, P, I


class MCUFS_NN(nn.Module):
    def __init__(self, d, k, c, total_epochs, lam=0.01, knn_k=5):
        super().__init__()

        self.d = d
        self.k = k
        self.c = c
        self.num_blocks = 4
        self.total_epochs = total_epochs
        self.knn_k = knn_k
        self.lora_rank = 2
        self.lam = lam

        self.head = Head(d, k, c)
        self.wum = WUM_Module(d, k, num_blocks=self.num_blocks, rank=self.lora_rank)
        self.inv_net = Parametrized_NewtonSchulz(c, K=3)
        self.gat = SparseGAT(k)

        self.alpha = nn.ParameterList([
            nn.Parameter(torch.tensor(0.1)) for _ in range(self.num_blocks)
        ])
        self.beta = nn.ParameterList([
            nn.Parameter(torch.tensor(0.01)) for _ in range(self.num_blocks)
        ])
        self.gamma = nn.ParameterList([
            nn.Parameter(torch.tensor(0.01)) for _ in range(self.num_blocks)
        ])
        self.mu = nn.ParameterList([
            nn.Parameter(torch.ones(c) * 1e-4) for _ in range(self.num_blocks)
        ])
        self.rho = nn.ParameterList([
            nn.Parameter(torch.tensor(2e-4)) for _ in range(self.num_blocks)
        ])
        self.eta = nn.ParameterList([
            nn.Parameter(torch.tensor(1e-3)) for _ in range(self.num_blocks)
        ])
        self.tau = nn.ParameterList([
            nn.Parameter(torch.tensor(0.1)) for _ in range(self.num_blocks)
        ])

        self.current_epoch = 0

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def _build_static_neighbors(self, L):
        s = min(self.knn_k, L.size(0) - 1)
        affinity = (-L).clamp_min(0).clone()
        affinity.fill_diagonal_(-torch.inf)
        neighbors = affinity.topk(s, dim=1, largest=True).indices
        return neighbors

    def forward(self, x, L):
        W, varphi, P, I = self.head(x)
        neighbors = self._build_static_neighbors(L)

        for t in range(self.num_blocks):
            f_X = torch.tanh(W.t() @ x)
            f_X_grad = 1 - f_X ** 2

            E = P @ P.t()
            O = self.inv_net(E)
            Q = (f_X @ P.t()) @ O

            L_GAT = self.gat(f_X, neighbors)
            L_hybrid = L + self.tau[t] * L_GAT

            P_grad = (
                -2 * self.beta[t] * (Q.t() @ f_X)
                + 2 * self.beta[t] * ((Q.t() @ Q) @ P)
                + 2 * self.gamma[t] * (P @ L_hybrid)
                + 2 * (varphi @ P)
                + 2 * self.alpha[t] * ((E - I) @ P)
            )

            P = torch.relu(P - self.mu[t].unsqueeze(1) * P_grad)
            varphi = varphi + self.rho[t] * (P @ P.t() - I)

            H_W = x - W @ f_X
            grad_W1 = -2 * (H_W @ f_X.t())
            grad_W2 = -2 * x @ ((W.t() @ H_W) * f_X_grad).t()
            grad_W3 = 2 * self.beta[t] * x @ ((f_X - Q @ P) * f_X_grad).t()
            reg_W = self.lam * self.wum(W, t)

            W_grad = grad_W1 + grad_W2 + grad_W3 + reg_W
            W = W - self.eta[t] * W_grad

        f_final = torch.tanh(W.t() @ x)
        recon_loss = torch.norm(x - W @ f_final, p="fro") ** 2

        epsilon = max(0.0, 1.0 - self.current_epoch / max(self.total_epochs, 1))
        inv_loss = epsilon * torch.norm(E @ O - I, p="fro") ** 2

        loss = recon_loss + inv_loss
        return W, loss
