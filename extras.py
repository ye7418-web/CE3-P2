import os
import numpy as np
import matplotlib.pyplot as plt
from ofdm import OFDMConfig, qam_mod, qam_demod, ofdm_mod, ofdm_demod, awgn, q
from channels import tdlc_profile, exp_pdp_profile, doppler_hz, tap_gains, apply_channel, freq_response

N_SLOTS = 60
EBN0 = np.arange(0, 31, 5)

def run(cfg, d, p, v_kmh):
    """BER مع perfect CSI و one-tap equalizer"""
    fd = doppler_hz(v_kmh)
    nb = cfg.n_sym * cfg.n_used * cfg.bps
    errs = np.zeros(len(EBN0))
    for _ in range(N_SLOTS):
        bits = np.random.randint(0, 2, nb)
        X = qam_mod(bits, cfg.M).reshape(cfg.n_sym, cfg.n_used)
        x = ofdm_mod(X, cfg)
        g = tap_gains(p, len(x), cfg.fs, fd)
        rx, H = apply_channel(x, d, g), freq_response(d, g, cfg)
        for j, e in enumerate(EBN0):
            Y = ofdm_demod(awgn(rx, e + 10*np.log10(cfg.bps)), cfg) / H
            errs[j] += np.sum(qam_demod(Y.reshape(-1), cfg.M) != bits)
    return errs / (nb * N_SLOTS)

def ber_qam_theory(M, ebn0_db):
    k = np.log2(M)
    g = 10**(ebn0_db/10)
    return (4/k) * (1 - 1/np.sqrt(M)) * q(np.sqrt(3*k/(M-1) * g))

if __name__ == "__main__":
    os.makedirs('figures', exist_ok=True)
    np.random.seed(5)
    th_rayl = 0.5*(1 - np.sqrt(10**(EBN0/10)/(1 + 10**(EBN0/10))))

    # ---- E1: numerology mu = 0, 1, 3 ----
    print('Numerology table (nfft=1024, normal CP = 72 samples):')
    plt.figure(figsize=(7, 5))
    plt.semilogy(EBN0, th_rayl, 'k:', label='theory flat Rayleigh')
    for mu in (0, 1, 3):
        cfg = OFDMConfig(mu=mu, M=4)
        cp_us = cfg.cp / cfg.fs * 1e6
        sym_us = (cfg.nfft + cfg.cp) / cfg.fs * 1e6
        fd = doppler_hz(120)
        print(f'  mu={mu}: SCS={cfg.scs/1e3:.0f} kHz, fs={cfg.fs/1e6:.2f} MHz, '
              f'CP={cp_us:.3f} us, symbol={sym_us:.2f} us, fd/SCS at 120 km/h = {fd/cfg.scs:.4f}')
        d, p = tdlc_profile(300, cfg.fs)
        plt.semilogy(EBN0, run(cfg, d, p, 120), 'o-', label=f'mu={mu} ({cfg.scs/1e3:.0f} kHz)')
    plt.ylim(1e-5, 1); plt.xlabel('Eb/N0 (dB)'); plt.ylabel('BER'); plt.grid(True, which='both'); plt.legend()
    plt.title('Numerology, TDL-C 300 ns, 120 km/h, perfect CSI')
    plt.savefig('figures/e1_numerology_ber.png', dpi=150)

    # ---- E2: QPSK / 16-QAM / 64-QAM على AWGN ----
    plt.figure(figsize=(7, 5))
    eb = np.arange(0, 21, 2)
    for M, c in ((4, 'b'), (16, 'g'), (64, 'r')):
        cfg = OFDMConfig(mu=0, M=M)
        nb = cfg.n_sym * cfg.n_used * cfg.bps
        ber = []
        for e in eb:
            tot = 0
            for _ in range(40):
                bits = np.random.randint(0, 2, nb)
                X = qam_mod(bits, M).reshape(cfg.n_sym, cfg.n_used)
                Y = ofdm_demod(awgn(ofdm_mod(X, cfg), e + 10*np.log10(cfg.bps)), cfg)
                tot += np.sum(qam_demod(Y.reshape(-1), M) != bits)
            ber.append(tot / (nb * 40))
        plt.semilogy(eb, ber, c + 'o', label=f'{M}-QAM sim')
        plt.semilogy(eb, ber_qam_theory(M, eb), c + '--', label=f'{M}-QAM theory')
    plt.ylim(1e-5, 1); plt.xlabel('Eb/N0 (dB)'); plt.ylabel('BER'); plt.grid(True, which='both'); plt.legend(fontsize=8)
    plt.title('OFDM over AWGN: QPSK, 16-QAM, 64-QAM')
    plt.savefig('figures/e2_qam_awgn.png', dpi=150)

    # ---- E3: قناة Project 1 (exponential PDP) ----
    plt.figure(figsize=(7, 5))
    plt.semilogy(EBN0, th_rayl, 'k:', label='theory flat Rayleigh')
    cfg = OFDMConfig(mu=0, M=4)
    for rms in (100, 300):
        d, p = exp_pdp_profile(rms, cfg.fs)
        for v in (3, 120):
            print(f'P1 channel: rms DS={rms} ns, v={v} km/h ...')
            plt.semilogy(EBN0, run(cfg, d, p, v), 'o-', label=f'P1 exp-PDP {rms} ns, {v} km/h')
    plt.ylim(1e-5, 1); plt.xlabel('Eb/N0 (dB)'); plt.ylabel('BER'); plt.grid(True, which='both'); plt.legend()
    plt.title('OFDM over the Project 1 exponential-PDP channel (perfect CSI)')
    plt.savefig('figures/e3_p1_channel.png', dpi=150)
    plt.show()