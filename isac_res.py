import os
import numpy as np
import matplotlib.pyplot as plt
from isac import simulate, C, FC

os.makedirs('figures', exist_ok=True)
N_USED, MU = 624, 3

# ---- range resolution: 0.5 / 1 / 2 x dR ----
rd0, ra, va, scs, T = simulate([(40.0, 0.0, 1.0)], n_used=N_USED, snr_db=40)
dR = C / (2 * N_USED * scs)
print(f'dR = c/(2B) = {dR:.3f} m   (B = {N_USED*scs/1e6:.1f} MHz)')

plt.figure(figsize=(7, 5))
for mult in (0.5, 1.0, 2.0):
    rd, ra, va, _, _ = simulate([(40.0, 0.0, 1.0), (40.0 + mult*dR, 0.0, 1.0)],
                                n_used=N_USED, snr_db=40)
    prof = rd[len(va)//2]                       # قطاع المدى عند سرعة 0 (dB)
    s = (ra > 30) & (ra < 55)
    plt.plot(ra[s], prof[s], label=f'separation = {mult} x dR = {mult*dR:.2f} m')
    # أعمق dip بين القمتين
    lin = 10**(prof/20)
    seg = lin[(ra > 40) & (ra < 40 + mult*dR)]
    dip = 20*np.log10(seg.min()) if len(seg) else float('nan')
    print(f'  separation {mult} x dR: dip between peaks = {dip:.1f} dB')
plt.ylim(-40, 3); plt.xlabel('Range (m)'); plt.ylabel('dB'); plt.grid(True); plt.legend()
plt.title(f'Range resolution check, c/(2B) = {dR:.2f} m')
plt.savefig('figures/d2_range_resolution_multi.png', dpi=150)

# ---- velocity resolution ----
n_sym = 64
lam = C / FC
dv = lam / (2 * n_sym * T)
print(f'\nTheoretical velocity resolution dv = lambda/(2*M*T) = {dv:.2f} m/s')
plt.figure(figsize=(7, 5))
for mult in (0.5, 1.0, 2.0):
    v1 = 10.0
    rd, ra, va, _, _ = simulate([(40.0, v1, 1.0), (40.0, v1 + mult*dv, 1.0)],
                                n_used=N_USED, n_sym=n_sym, snr_db=40)
    j = np.argmin(abs(ra - 40.0))
    prof = rd[:, j]
    s = (va > v1 - 15) & (va < v1 + 25)
    plt.plot(va[s], prof[s], label=f'separation = {mult} x dv = {mult*dv:.2f} m/s')
plt.ylim(-40, 3); plt.xlabel('Velocity (m/s)'); plt.ylabel('dB'); plt.grid(True); plt.legend()
plt.title(f'Velocity resolution check, dv = {dv:.2f} m/s')
plt.savefig('figures/d2_velocity_resolution.png', dpi=150)
plt.show()