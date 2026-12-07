import os, time
import numpy as np
import torch, torch.nn as nn
import matplotlib.pyplot as plt
from ofdm import OFDMConfig, qam_mod, qam_demod, ofdm_mod, ofdm_demod, awgn
from channels import doppler_hz, tap_gains, apply_channel, freq_response
from estimators import pilot_positions, ls_estimate, lmmse_weights, lmmse_apply

# TR 38.901 TDL-A/B/C/D (مكتوبة من الذاكرة: راجعها مع الـ spec أو Sionna)
TDL = {
 'A': ([0.0000,0.3819,0.4025,0.5868,0.4610,0.5375,0.6708,0.5750,0.7618,1.5375,1.8978,2.2242,2.1718,2.4942,2.5119,3.0582,4.0810,4.4579,4.5695,4.7966,5.0066,5.3043,9.6586],
       [-13.4,0,-2.2,-4,-6,-8.2,-9.9,-10.5,-7.5,-15.9,-6.6,-16.7,-12.4,-15.2,-10.8,-11.3,-12.7,-16.2,-18.3,-18.9,-16.6,-19.9,-29.7]),
 'B': ([0.0000,0.1072,0.2155,0.2095,0.2870,0.2986,0.3752,0.5055,0.3681,0.3697,0.5700,0.5283,1.1021,1.2756,1.5474,1.7842,2.0169,2.8294,3.0219,3.6187,4.1067,4.2790,4.7834],
       [0,-2.2,-4,-3.2,-9.8,-3.2,-3.4,-5.2,-7.6,-3,-8.9,-9,-4.8,-5.7,-7.5,-1.9,-7.6,-12.2,-9.8,-11.4,-14.9,-9.2,-11.3]),
 'C': ([0,0.2099,0.2219,0.2329,0.2176,0.6366,0.6448,0.6560,0.6584,0.7935,0.8213,0.9336,1.2285,1.3083,2.1704,2.7105,4.2589,4.6003,5.4902,5.6077,6.3065,6.6374,7.0427,8.6523],
       [-4.4,-1.2,-3.5,-5.2,-2.5,0,-2.2,-3.9,-7.7,-7.1,-10.7,-11.1,-5.1,-6.8,-8.7,-13.2,-13.9,-13.9,-15.8,-17.1,-16,-15.7,-21.6,-22.8]),
 'D': ([0,0,0.035,0.612,1.363,1.405,1.804,2.596,1.775,4.042,7.937,9.424,9.708,12.525],
       [-0.2,-13.5,-18.8,-21,-22.8,-17.9,-20.1,-21.9,-22.9,-27.8,-23.6,-24.8,-30.0,-27.7]),
}
K_D = 13.3

CFG = OFDMConfig(mu=0, M=4)
LS_IDX, KS_IDX = pilot_positions(CFG)
SPEEDS = [3, 30, 60, 120]
SNR_LIST = [0, 5, 10, 15, 20, 25, 30]

def profile(name, ds_ns, fs):
    dl, pdb = TDL[name]
    d = np.round(np.array(dl) * ds_ns * 1e-9 * fs).astype(int)
    p = 10**(np.array(pdb)/10)
    return d, p/p.sum()

def channel(name, ds, v):
    d, p = profile(name, ds, CFG.fs)
    n = CFG.n_sym*(CFG.nfft+CFG.cp)
    g = tap_gains(p, n, CFG.fs, doppler_hz(v))
    if name == 'D':
        K = 10**(K_D/10)
        los = np.sqrt(p[0]*K/(K+1)) * np.exp(1j*np.random.uniform(0, 2*np.pi))
        g[0] = np.sqrt(1/(K+1)) * g[0] + los
    return d, p, g

def gen(models, n, seed):
    np.random.seed(seed)
    ls, ks = LS_IDX, KS_IDX
    Xin = np.zeros((n, 2, len(ls), len(ks)), np.float32)
    Yt = np.zeros((n, 2, CFG.n_sym, CFG.n_used), np.float32)
    for i in range(n):
        name = models[np.random.randint(len(models))]
        ds = np.random.choice([100, 300])
        v = np.random.choice(SPEEDS)
        s = np.random.uniform(0, 30)
        d, p, g = channel(name, ds, v)
        H = freq_response(d, g, CFG)
        Hp = H[np.ix_(ls, ks)]
        Hp = Hp + np.sqrt(10**(-s/10)/2)*(np.random.randn(*Hp.shape)+1j*np.random.randn(*Hp.shape))
        Xin[i, 0], Xin[i, 1] = Hp.real, Hp.imag
        Yt[i, 0], Yt[i, 1] = H.real, H.imag
    return torch.tensor(Xin), torch.tensor(Yt)

class Net(nn.Module):
    def __init__(self, ch=32):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(2, ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(ch, 2, 3, padding=1))
    def forward(self, x):
        up = nn.functional.interpolate(x, size=(x.shape[2], CFG.n_used), mode='bilinear', align_corners=True)
        t = torch.arange(CFG.n_sym, dtype=torch.float32)
        ls = torch.tensor(LS_IDX, dtype=torch.float32)
        idx = torch.clamp(torch.searchsorted(ls, t, right=True) - 1, 0, len(ls)-2)
        w = ((t - ls[idx]) / (ls[idx+1] - ls[idx])).clamp(0, 1)[None, None, :, None]
        base = up[:, :, idx, :]*(1-w) + up[:, :, idx+1, :]*w
        return base + self.f(base)

def evaluate(net, name, v, n, ds=300):
    ls, ks = LS_IDX, KS_IDX
    mask = np.ones((CFG.n_sym, CFG.n_used), bool)
    mask[np.ix_(ls, ks)] = False
    d0, p0 = profile(name, ds, CFG.fs)
    Wm = {s: lmmse_weights(CFG, d0, p0, 10**(s/10)) for s in SNR_LIST}
    keys = ('ls', 'lmmse', 'cnn', 'perfect')
    ber = {k: np.zeros(len(SNR_LIST)) for k in keys}
    mse = {k: np.zeros(len(SNR_LIST)) for k in keys[:3]}
    nb_tot = 0
    for _ in range(n):
        bits = np.random.randint(0, 2, CFG.n_sym*CFG.n_used*CFG.bps)
        X = qam_mod(bits, CFG.M).reshape(CFG.n_sym, CFG.n_used)
        Xp = X.copy()
        Xp[np.ix_(ls, ks)] = 1.0
        d, p, g = channel(name, ds, v)
        H = freq_response(d, g, CFG)
        rx = apply_channel(ofdm_mod(Xp, CFG), d, g)
        bt = qam_demod(X[mask].reshape(-1), CFG.M)
        nb_tot += len(bt)
        for j, s in enumerate(SNR_LIST):
            Y = ofdm_demod(awgn(rx, s), CFG)
            Hls, Hp = ls_estimate(Y, Xp, CFG)
            Hmm = lmmse_apply(Y, Xp, CFG, Wm[s])
            inp = torch.tensor(np.stack([Hp.real, Hp.imag])[None], dtype=torch.float32)
            with torch.no_grad():
                o = net(inp)[0].numpy()
            Hc = o[0] + 1j*o[1]
            for k, He in (('ls', Hls), ('lmmse', Hmm), ('cnn', Hc), ('perfect', H)):
                ber[k][j] += np.sum(qam_demod((Y/He)[mask].reshape(-1), CFG.M) != bt)
            for k, He in (('ls', Hls), ('lmmse', Hmm), ('cnn', Hc)):
                mse[k][j] += np.mean(np.abs(He - H)**2)
    return {k: x/nb_tot for k, x in ber.items()}, {k: x/n for k, x in mse.items()}

if __name__ == "__main__":
    os.makedirs('figures', exist_ok=True)
    torch.manual_seed(0)
    net = Net()
    n_params = sum(p.numel() for p in net.parameters())
    print('CNN parameters:', n_params, flush=True)

    print('Generating training data (TDL-A/C) ...', flush=True)
    Xtr, Ytr = gen(['A', 'C'], 3000, seed=10)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    EPOCHS, BS = 40, 32
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    t0 = time.time()
    for ep in range(EPOCHS):
        perm = torch.randperm(len(Xtr))
        tot = 0
        for i in range(0, len(Xtr), BS):
            b = perm[i:i+BS]
            loss = nn.functional.mse_loss(net(Xtr[b]), Ytr[b])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()*len(b)
        sched.step()
        print(f'epoch {ep+1}/{EPOCHS}  train MSE {tot/len(Xtr):.4f}  ({time.time()-t0:.0f}s)', flush=True)
    torch.save(net.state_dict(), 'cnn_est.pt')

    N_TEST = 150
    results = {}
    for name, tag in (('C', 'TDL-C (seen)'), ('B', 'TDL-B (unseen)'), ('D', 'TDL-D (unseen, LOS)')):
        np.random.seed(50)
        print('Testing', tag, 'at 120 km/h ...', flush=True)
        results[tag] = evaluate(net, name, 120, N_TEST)

    i20 = SNR_LIST.index(20)
    print('\nTABLE II: 120 km/h, 300 ns, QPSK, Eb/N0 = 20 dB, CNN params =', n_params)
    print('Channel | MSE LS / LMMSE / CNN | BER LS / LMMSE / CNN / perfect')
    for tag, (ber, mse) in results.items():
        print(f"{tag} | {mse['ls'][i20]:.1e} / {mse['lmmse'][i20]:.1e} / {mse['cnn'][i20]:.1e} | "
              f"{ber['ls'][i20]:.1e} / {ber['lmmse'][i20]:.1e} / {ber['cnn'][i20]:.1e} / {ber['perfect'][i20]:.1e}")

    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for c, (tag, (ber, mse)) in enumerate(results.items()):
        for k, lab, m in (('ls', 'LS', 'o-'), ('lmmse', 'LMMSE', 's-'), ('cnn', 'CNN', '^-')):
            ax[0, c].semilogy(SNR_LIST, mse[k], m, label=lab)
            ax[1, c].semilogy(SNR_LIST, ber[k], m, label=lab)
        ax[1, c].semilogy(SNR_LIST, ber['perfect'], 'k--', label='perfect CSI')
        ax[0, c].set_title(tag + ': MSE'); ax[1, c].set_title(tag + ': BER')
        for r in (0, 1):
            ax[r, c].set_xlabel('Eb/N0 (dB)'); ax[r, c].grid(True, which='both'); ax[r, c].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig('figures/c_cnn_120kmh.png', dpi=150)
    plt.show()