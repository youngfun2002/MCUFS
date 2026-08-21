import numpy as np

def tanh(x):
    exp = np.exp(x)
    exp_x = np.exp(-x)

    inf_indices = np.isinf(exp_x)
    exp_x[inf_indices] = np.finfo(float).max
    inf_indices = np.isinf(exp)
    exp[inf_indices] = np.finfo(float).max
    
    numerator = exp - exp_x
    denominator = exp + exp_x

    denominator[denominator == 0] = np.finfo(float).eps

    tanh = numerator / denominator
    return tanh

def relu(x):
    return np.maximum(0, x)

def ACGFS(x, w, d, m, n, fi, I, nd, beta, gama, alpha, L, eta, miu, ro):
    # f(X) = \sigma_1(W^T X)
    f_x = tanh(np.matmul(w.T, x))
    f_x_ = 1 - f_x ** 2

    ntn_inv = np.linalg.inv(np.matmul(n, n.T) + I)
    nm_t = np.matmul(f_x, n.T)
    nm = np.matmul(nm_t, ntn_inv)

    n_grad = -2 * beta * np.matmul(nm.T, f_x) \
             + 2 * beta * np.matmul(np.matmul(nm.T, nm), n) \
             + 2 * gama * np.matmul(n, L) \
             + 2 * np.matmul(fi, n) \
             + 2 * alpha * np.matmul((np.matmul(n, n.T) - I), n)
    
    nn = n - miu * n_grad
    nn = relu(nn)

    n_fi = fi + ro * (np.matmul(nn, nn.T) - I)

    h_w = x - np.matmul(w, f_x)  # h(W) = X - W f(X)
    
    grad_part1 = -2 * np.matmul(h_w, f_x.T)
    
    term2_inner = np.matmul(w.T, h_w) * f_x_
    grad_part2 = -2 * np.matmul(x, term2_inner.T)

    grad_part3 = 2 * nd * np.matmul(d, w)

    term4_inner = (f_x - np.matmul(nm, nn)) * f_x_
    grad_part4 = 2 * beta * np.matmul(x, term4_inner.T)
    
    grad_W = grad_part1 + grad_part2 + grad_part3 + grad_part4
    nw = w - eta * grad_W

    w_norms = np.linalg.norm(nw, ord=2, axis=1)
    d = np.diag(1.0 / (2.0 * w_norms + 1e-8)) # 加上极小值防止除零异常

    return nw, d, nm, nn, n_fi
