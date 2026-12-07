import os
import numpy as np
import matplotlib.pyplot as plt
from ofdm import OFDMConfig, qam_mod, qam_demod, ofdm_mod, ofdm_demod, awgn, q

N_USED = 600

# ---------------- B1: PAPR CCDF ----------------
def papr_samples(kind, M, total=20000, nfft=4096, batch=500):
    cfg = OFDMConfig(nfft=nfft, n_used=N_USED, M=M)
    bins = cfg.used_bins()
    out = []
    for _ in range(total // batch):
        bits = np.random.randint(0, 2, batch * N_USED * cfg.bps)
        S = qam_mod(bits, M).reshape(batch, N_USED)
        if kind == 'dft':
            S = np.fft.fft(S, axis=1) / np.sqrt(N_USED)
        X = np.zeros((batch, nfft), complex)
        X[:, bins] = S
        p = np.abs(np.fft.ifft(X, axis=1))**2
        out.append(10*np.log10(p.max(axis=1) / p.mean(axis=1)))
    return np.concatenate(out)

# ---------------- B2: CFO ----------------
def add_cfo(x, eps, nfft):
    return x * np.exp(2j*np.pi*eps*np.arange(len(x))/nfft)

def remove_cpe(Y, X):
    ph = np.angle(np.sum(Y*np.conj(X), axis=1, keepdims=True))
    return Y*np.exp(-1j*ph)

def ber_cfo(eps, M, ebn0, n_slots=60):
    cfg = OFDMConfig(mu=0, M=M)
    nb = cfg.n_sym * cfg.n_used * cfg.bps
    errs = np.zeros(len(ebn0))
    for _ in range(n_slots):
        bits = np.random.randint(0, 2, nb)
        X = qam_mod(bits, cfg.M).reshape(cfg.n_sym, cfg.n_used)
        x = add_cfo(ofdm_mod(X, cfg), eps, cfg.nfft)
        for j, e in enumerate(ebn0):
            Y = remove_cpe(ofdm_demod(awgn(x, e + 10*np.log10(cfg.bps)), cfg), X)
            errs[j] += np.sum(qam_demod(Y.reshape(-1), cfg.M) != bits)
    return errs / (nb * n_slots)

def constellation(eps, snr_db=30, n_slots=3):
    cfg = OFDMConfig(mu=0, M=16)
    pts = []
    for _ in range(n_slots):
        bits = np.random.randint(0, 2, cfg.n_sym * cfg.n_used * cfg.bps)
        X = qam_mod(bits, cfg.M).reshape(cfg.n_sym, cfg.n_used)
        x = add_cfo(ofdm_mod(X, cfg), eps, cfg.nfft)
        Y = ofdm_demod(awgn(x, snr_db), cfg)
        pts.append(remove_cpe(Y, X).reshape(-1))
    return np.concatenate(pts)

if __name__ == "__main__":
    os.makedirs('figures', exist_ok=True)
    np.random.seed(3)

    # ---- B1 ----
    thr = np.arange(2, 13.01, 0.1)
    plt.figure(figsize=(7, 5))
    for kind, M, style in (('cp', 4, 'b-'), ('cp', 16, 'b--'), ('dft', 4, 'r-'), ('dft', 16, 'r--')):
        name = ('CP-OFDM' if kind == 'cp' else 'DFT-s-OFDM') + (' QPSK' if M == 4 else ' 16-QAM')
        p = papr_samples(kind, M)
        plt.semilogy(thr, [(p > t).mean() for t in thr], style, label=name)
        print(f'PAPR {name}: {np.percentile(p, 99.9):.2f} dB at CCDF=1e-3')
    plt.ylim(1e-4, 1); plt.xlabel('PAPR0 (dB)'); plt.ylabel('CCDF = Pr(PAPR > PAPR0)')
    plt.grid(True, which='both'); plt.legend(); plt.title('PAPR CCDF')
    plt.savefig('figures/b1_papr_ccdf.png', dpi=150)

    # ---- B2: BER حتى 40 dB، QPSK و16-QAM ----
    ebn0 = np.arange(0, 41, 4)
    plt.figure(figsize=(7, 5))
    for M, mk in ((4, 'o'), (16, 's')):
        for eps, c in ((0.0, 'k'), (0.05, 'C0'), (0.1, 'C3')):
            print(f'CFO M={M} eps={eps} ...', flush=True)
            plt.semilogy(ebn0, ber_cfo(eps, M, ebn0), color=c, marker=mk, label=f'{M}-QAM, eps={eps}')
    plt.ylim(1e-5, 1); plt.xlabel('Eb/N0 (dB)'); plt.ylabel('BER')
    plt.grid(True, which='both'); plt.legend(fontsize=8)
    plt.title('Effect of CFO (CPE removed, ICI only)')
    plt.savefig('figures/b2_cfo_ber.png', dpi=150)

    # ---- constellation ----
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for a, eps in zip(ax, (0.0, 0.05, 0.1)):
        z = constellation(eps)
        a.plot(z.real, z.imag, '.', ms=1)
        a.set_title(f'16-QAM, eps={eps}, SNR=30 dB')
        a.set_xlim(-1.6, 1.6); a.set_ylim(-1.6, 1.6); a.set_aspect('equal'); a.grid(True)
    plt.tight_layout()
    plt.savefig('figures/b2_cfo_constellation.png', dpi=150)
    plt.show()