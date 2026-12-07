import os
import numpy as np
from scipy.special import erfc

# ---------- QAM (Gray, unit average power) ----------
def _pam_table(k):
    L = 2**k
    table = np.zeros(L)
    for n in range(L):
        g = n ^ (n >> 1)
        table[g] = 2*n - (L-1)
    return table

def qam_mod(bits, M):
    k = int(np.log2(M)) // 2
    bits = bits.reshape(-1, 2*k)
    w = 2**np.arange(k-1, -1, -1)
    gi = bits[:, :k] @ w
    gq = bits[:, k:] @ w
    t = _pam_table(k)
    norm = np.sqrt(2*(2**(2*k)-1)/3)
    return (t[gi] + 1j*t[gq]) / norm

def qam_demod(sym, M):
    k = int(np.log2(M)) // 2
    L = 2**k
    norm = np.sqrt(2*(L**2-1)/3)
    def axis(x):
        n = np.clip(np.round((x*norm + (L-1))/2), 0, L-1).astype(int)
        g = n ^ (n >> 1)
        return ((g[:, None] >> np.arange(k-1, -1, -1)) & 1)
    return np.hstack([axis(sym.real), axis(sym.imag)]).reshape(-1)

# ---------- Numerology ----------
class OFDMConfig:
    def __init__(self, mu=0, nfft=1024, n_used=624, M=4, n_sym=14):
        self.mu = mu
        self.scs = 15e3 * 2**mu
        self.nfft = nfft
        self.n_used = n_used
        self.cp = int(round(nfft * 144/2048))
        self.M = M
        self.bps = int(np.log2(M))
        self.n_sym = n_sym
        self.fs = self.scs * nfft

    def used_bins(self):
        h = self.n_used // 2
        neg = np.arange(self.nfft - h, self.nfft)
        pos = np.arange(1, h + 1)
        return np.r_[neg, pos]

# ---------- Tx / Rx ----------
def ofdm_mod(grid, cfg):
    X = np.zeros((grid.shape[0], cfg.nfft), complex)
    X[:, cfg.used_bins()] = grid
    x = np.fft.ifft(X, axis=1) * np.sqrt(cfg.nfft)
    x = np.hstack([x[:, -cfg.cp:], x])
    return x.reshape(-1)

def ofdm_demod(y, cfg):
    L = cfg.nfft + cfg.cp
    y = y.reshape(-1, L)[:, cfg.cp:]
    Y = np.fft.fft(y, axis=1) / np.sqrt(cfg.nfft)
    return Y[:, cfg.used_bins()]

def awgn(x, snr_db):
    s2 = 10**(-snr_db/10)
    n = np.sqrt(s2/2) * (np.random.randn(*x.shape) + 1j*np.random.randn(*x.shape))
    return x + n

def q(x): return 0.5*erfc(x/np.sqrt(2))

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    os.makedirs('figures', exist_ok=True)
    np.random.seed(0)
    cfg = OFDMConfig(mu=0, M=4)
    ebn0 = np.arange(0, 11)
    ber = []
    for e in ebn0:
        nb = cfg.n_sym * cfg.n_used * cfg.bps * 200
        bits = np.random.randint(0, 2, nb)
        tot = 0
        for chunk in bits.reshape(200, -1):
            grid = qam_mod(chunk, cfg.M).reshape(cfg.n_sym, cfg.n_used)
            y = awgn(ofdm_mod(grid, cfg), e + 10*np.log10(cfg.bps))
            rb = qam_demod(ofdm_demod(y, cfg).reshape(-1), cfg.M)
            tot += np.sum(rb != chunk)
        ber.append(tot / nb)
    plt.semilogy(ebn0, ber, 'o-', label='simulation')
    plt.semilogy(ebn0, q(np.sqrt(2*10**(ebn0/10))), '--', label='theory QPSK')
    plt.xlabel('Eb/N0 (dB)'); plt.ylabel('BER'); plt.grid(True, which='both'); plt.legend()
    plt.savefig('figures/ofdm_awgn_check.png', dpi=150); plt.show()
    