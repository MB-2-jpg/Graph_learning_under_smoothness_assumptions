import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def kalofolias_fbf(z, alpha, beta, w0, d0, gamma, epsilon, i_max, threshold):
    n = d0.size
    w = w0.copy()
    d = d0.copy()
    p = np.empty_like(w)
    y = np.empty_like(w)
    sw = np.zeros(n)
    sp = np.zeros(n)
    yd = np.empty(n)
    pd = np.empty(n)
    for iteration in range(1, i_max + 1):
        sw[:] = 0.0
        sp[:] = 0.0
        e = 0
        for i in range(n - 1):
            for j in range(i + 1, n):
                we = w[e]
                ye = we - gamma * (2 * beta * we + (d[i] + d[j]))
                pe = max(0.0, ye - 2 * gamma * z[e])
                y[e] = ye
                p[e] = pe
                sw[i] += we
                sw[j] += we
                sp[i] += pe
                sp[j] += pe
                e += 1
        for i in range(n):
            yd[i] = d[i] + gamma * sw[i]
            root = np.sqrt(yd[i] * yd[i] + 4 * alpha * gamma)
            if yd[i] > 0:
                pd[i] = -2 * alpha * gamma / (yd[i] + root)
            else:
                pd[i] = (yd[i] - root) / 2
        wnorm = 0.0
        wdiff = 0.0
        e = 0
        for i in range(n - 1):
            for j in range(i + 1, n):
                old = w[e]
                q = p[e] - gamma * (2 * beta * p[e] + (pd[i] + pd[j]))
                new = old - y[e] + q
                wnorm += old * old
                wdiff += (new - old) ** 2
                w[e] = new
                e += 1
        dnorm = 0.0
        ddiff = 0.0
        for i in range(n):
            old = d[i]
            new = old - yd[i] + (pd[i] + gamma * sp[i])
            dnorm += old * old
            ddiff += (new - old) ** 2
            d[i] = new
        rw = np.sqrt(wdiff) / max(np.sqrt(wnorm), threshold)
        rd = np.sqrt(ddiff) / max(np.sqrt(dnorm), threshold)
        if rw < epsilon and rd < epsilon:
            return p, pd, iteration, True
    return p, pd, i_max, False


@njit(cache=True, nogil=True)
def dong_fbf(z, alpha, w0, c0, gamma, epsilon, i_max, threshold, n):
    w = w0.copy()
    c = c0
    p = np.empty_like(w)
    y = np.empty_like(w)
    sw = np.zeros(n)
    sp = np.zeros(n)
    pc = c0
    for iteration in range(1, i_max + 1):
        sw[:] = 0.0
        sp[:] = 0.0
        sum_w = 0.0
        e = 0
        for i in range(n - 1):
            for j in range(i + 1, n):
                we = w[e]
                sw[i] += we
                sw[j] += we
                sum_w += we
                e += 1
        yc = c + gamma * 2 * sum_w
        pc = yc - gamma * n
        sum_p = 0.0
        e = 0
        for i in range(n - 1):
            for j in range(i + 1, n):
                ye = w[e] - gamma * (2 * alpha * (2 * w[e] + (sw[i] + sw[j])) + 2 * c)
                pe = max(0.0, ye - 2 * gamma * z[e])
                y[e] = ye
                p[e] = pe
                sp[i] += pe
                sp[j] += pe
                sum_p += pe
                e += 1
        wnorm = 0.0
        wdiff = 0.0
        e = 0
        for i in range(n - 1):
            for j in range(i + 1, n):
                old = w[e]
                q = p[e] - gamma * (2 * alpha * (2 * p[e] + (sp[i] + sp[j])) + 2 * pc)
                new = old - y[e] + q
                wnorm += old * old
                wdiff += (new - old) ** 2
                w[e] = new
                e += 1
        new_c = c - yc + (pc + gamma * 2 * sum_p)
        rw = np.sqrt(wdiff) / max(np.sqrt(wnorm), threshold)
        rc = abs(new_c - c) / max(abs(c), threshold)
        c = new_c
        constraint_error = abs(2 * sum_p - n) / n
        if rw < epsilon and rc < epsilon and constraint_error < epsilon:
            return p, pc, iteration, True
    return p, pc, i_max, False
