import numpy as np

def tanh(x):
    exp = np.exp(x)
    exp_x = np.exp(-x)

    # 防止溢出
    inf_indices = np.isinf(exp_x)
    exp_x[inf_indices] = np.finfo(float).max
    inf_indices = np.isinf(exp)
    exp[inf_indices] = np.finfo(float).max

    # 计算 tanh 的分子和分母
    numerator = exp - exp_x
    denominator = exp + exp_x

    # 处理分母为 0 的情况，避免除零错误
    denominator[denominator == 0] = np.finfo(float).eps

    # 计算 tanh 函数值
    tanh = numerator / denominator
    return tanh

def relu(x):
    return np.maximum(0, x)


# 注意：函数签名中新增了参数 `alpha`，对应论文中增广拉格朗日惩罚项的超参数
def ACGFS(x, w, d, m, n, fi, I, nd, beta, gama, alpha, L, eta, miu, ro):
    # f(X) = \sigma_1(W^T X)
    f_x = tanh(np.matmul(w.T, x))
    f_x_ = 1 - f_x ** 2

    # Eq 13: 更新聚类中心 Q (对应代码中的 m)
    ntn_inv = np.linalg.inv(np.matmul(n, n.T) + I)
    nm_t = np.matmul(f_x, n.T)
    nm = np.matmul(nm_t, ntn_inv)

    # Eq 15: 更新聚类表示 P (对应代码中的 n)
    # 修复项：补齐了所有系数 2，更正了 \varphi*P 的加号，补充了遗漏的 \alpha(PP^T - I)P 项
    n_grad = -2 * beta * np.matmul(nm.T, f_x) \
             + 2 * beta * np.matmul(np.matmul(nm.T, nm), n) \
             + 2 * gama * np.matmul(n, L) \
             + 2 * np.matmul(fi, n) \
             + 2 * alpha * np.matmul((np.matmul(n, n.T) - I), n)
    
    nn = n - miu * n_grad
    nn = relu(nn)

    # Eq 11d: 更新拉格朗日乘子 \varphi (对应代码中的 fi)
    # 修复项：更正了更新方向，由减号改为加号 (+)
    n_fi = fi + ro * (np.matmul(nn, nn.T) - I)

    # Eq 19: 更新特征权重矩阵 W (对应代码中的 w)
    # 修复项：严格按照链式法则与矩阵微积分重构重构误差项的导数
    h_w = x - np.matmul(w, f_x)  # h(W) = X - W f(X)
    
    # 梯度第1部分：外部 W 的导数 -> -2 h(W) f(X)^T
    grad_part1 = -2 * np.matmul(h_w, f_x.T)
    
    # 梯度第2部分：内部 W 的导数 -> -2 X [W^T h(W) \odot \sigma_1'(f(X))]^T
    term2_inner = np.matmul(w.T, h_w) * f_x_
    grad_part2 = -2 * np.matmul(x, term2_inner.T)
    
    # 梯度第3部分：正则化项导数 -> 2 \lambda D W
    grad_part3 = 2 * nd * np.matmul(d, w)
    
    # 梯度第4部分：聚类误差项导数 -> 2 \beta X [(f(X) - QP) \odot \sigma_1'(f(X))]^T
    term4_inner = (f_x - np.matmul(nm, nn)) * f_x_
    grad_part4 = 2 * beta * np.matmul(x, term4_inner.T)
    
    # 合并总梯度并更新
    grad_W = grad_part1 + grad_part2 + grad_part3 + grad_part4
    nw = w - eta * grad_W

    # Eq 18下方定义: 更新对角矩阵 D (对应代码中的 d)
    # 修复项：原代码错误地直接使用二范数，应为 d_{ii} = 1 / (2 ||w_i||_2)
    w_norms = np.linalg.norm(nw, ord=2, axis=1)
    d = np.diag(1.0 / (2.0 * w_norms + 1e-8)) # 加上极小值防止除零异常

    return nw, d, nm, nn, n_fi