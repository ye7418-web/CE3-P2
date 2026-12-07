import os
import numpy as np
import matplotlib.pyplot as plt
from ofdm import OFDMConfig, qam_mod, ofdm_mod

C = 3e8
FC = 28e9                      # تردد الـ carrier (mmWave)

def simulate(targets, mu=3, nfft=1024, n_used=624, n_sym=64, snr_db=20, seed=0):
    """targets: قائمة (range_m, velocity_mps, amp). بيرجع range-Doppler map (dB)"""
    np.random.seed(seed)
    cfg = OFDMConfig(mu=mu, nfft=nfft, n_used=n_used, M=4, n_sym=n_sym)
    scs = cfg.scs
    T = (nfft + cfg.cp) / cfg.fs                 # مدة OFDM symbol كاملة
    k = np.arange(n_used) - n_used // 2          # فهرس الـ subcarrier حوالين الـ DC

    bits = np.random.randint(0, 2, n_sym * n_used * cfg.bps)
    X = qam_mod(bits, cfg.M).reshape(n_sym, n_used)

    # القناة: كل target بيدي تأخير (range) وإزاحة دوبلر (velocity)
    Y = np.zeros_like(X)
    l = np.arange(n_sym)[:, None]
    for r, v, a in targets:
        tau = 2*r/C
        fd = 2*v*FC/C
        Y += a * X * np.exp(-2j*np.pi*k[None, :]*scs*tau) * np.exp(2j*np.pi*fd*l*T)

    # ضوضاء بنسبة snr_db (بالنسبة لقدرة الـ echo الأقوى)
    pw = np.mean(np.abs(Y)**2)
    s2 = pw / 10**(snr_db/10)
    Y += np.sqrt(s2/2)*(np.random.randn(*Y.shape) + 1j*np.random.randn(*Y.shape))

    # القسمة العنصرية ثم 2-D FFT
    Z = Y / X                                    # (n_sym, n_used)
    n_r, n_d = 4*n_used, 4*n_sym                 # zero-padding لتنعيم الرسم فقط
    rng = np.fft.ifft(Z, n=n_r, axis=1)          # التردد -> المدى
    rd = np.fft.fftshift(np.fft.fft(rng, n=n_d, axis=0), axes=0)   # الزمن -> دوبلر
    rd = 20*np.log10(np.abs(rd) / np.abs(rd).max() + 1e-12)

    r_axis = np.arange(n_r) * C / (2 * n_r * scs)                # متر
    v_axis = np.fft.fftshift(np.fft.fftfreq(n_d, T)) * C / (2*FC)   # م/ث
    return rd, r_axis, v_axis, scs, T

def peaks(rd, r_axis, v_axis, n=2, guard=(25, 12)):
    """بيطلع أقوى n قمم مع إخفاء ما حولها"""
    m = rd.copy(); found = []
    for _ in range(n):
        i, j = np.unravel_index(np.argmax(m), m.shape)
        found.append((r_axis[j], v_axis[i], m[i, j]))
        m[max(0, i-guard[1]):i+guard[1], max(0, j-guard[0]):j+guard[0]] = -200
    return found

if __name__ == "__main__":
    os.makedirs('figures', exist_ok=True)
    targets = [(40.0, 15.0, 1.0), (75.0, -8.0, 0.7)]
    rd, r_axis, v_axis, scs, T = simulate(targets)
    sel = r_axis <= 150

    plt.figure(figsize=(7, 5))
    plt.pcolormesh(r_axis[sel], v_axis, rd[:, sel], vmin=-50, vmax=0, shading='auto')
    plt.colorbar(label='dB')
    plt.xlabel('Range (m)'); plt.ylabel('Velocity (m/s)')
    plt.title('Range-Doppler map (OFDM ISAC, 28 GHz)')
    plt.savefig('figures/d2_range_doppler.png', dpi=150)

    print('True targets  :', [(r, v) for r, v, _ in targets])
    for r, v, p in peaks(rd[:, sel], r_axis[sel], v_axis, n=2):
        print(f'Estimated peak: range={r:.1f} m, velocity={v:.1f} m/s')

    # ---- التحقق من الـ range resolution = c/(2B) ----
    print('\nRange resolution check:')
    plt.figure(figsize=(7, 5))
    for n_used in (156, 312, 624):
        B = n_used * scs
        res_theory = C / (2*B)
        # هدفين متقاربين بفرق = 2 x resolution، لازم يتفصلوا
        d = 2 * res_theory
        rd2, ra, va, _, _ = simulate([(40.0, 0.0, 1.0), (40.0 + d, 0.0, 1.0)], n_used=n_used, snr_db=40)
        prof = 10**(rd2[len(va)//2] / 20)            # قطاع المدى عند سرعة صفر
        s2 = (ra > 30) & (ra < 60)
        plt.plot(ra[s2], 20*np.log10(prof[s2]+1e-12), label=f'B = {B/1e6:.0f} MHz, c/2B = {res_theory:.2f} m')
        print(f'  B = {B/1e6:6.1f} MHz -> c/(2B) = {res_theory:.3f} m')
    plt.ylim(-40, 3); plt.xlabel('Range (m)'); plt.ylabel('dB'); plt.grid(True); plt.legend()
    plt.title('Two targets separated by 2 x c/(2B)')
    plt.savefig('figures/d2_range_resolution.png', dpi=150)
    plt.show()