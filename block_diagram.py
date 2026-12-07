import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

os.makedirs('figures', exist_ok=True)
fig, ax = plt.subplots(figsize=(13, 5.6))
ax.set_xlim(0, 13.4); ax.set_ylim(0, 5.6); ax.axis('off')
EC = '#1f3b5c'

def box(x, y, text, color='#eef3f8'):
    ax.add_patch(FancyBboxPatch((x, y), 1.8, 0.9, boxstyle='round,pad=0.05', fc=color, ec=EC, lw=1.3))
    ax.text(x + 0.9, y + 0.45, text, ha='center', va='center', fontsize=8)

def arrow(p, q, color=EC):
    ax.annotate('', xy=q, xytext=p, arrowprops=dict(arrowstyle='->', color=color, lw=1.3))

def line(p, q, color=EC):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=1.3)

# الصف الأول
top = [('Bits', 0.2), ('QAM mapper\n(QPSK/16/64)', 2.3), ('Pilot insertion\n(4 sc x 3 sym)', 4.4),
       ('IFFT + CP', 6.5), ('Channel\nAWGN / TDL-A..D', 8.6), ('Remove CP\n+ FFT', 10.7)]
for t, x in top:
    box(x, 4.2, t)
for i in range(len(top) - 1):
    arrow((top[i][1] + 1.85, 4.65), (top[i+1][1] - 0.05, 4.65))

# الصف التاني
box(10.7, 2.4, 'Channel estimator\nLS | LMMSE | CNN', '#fdf0d5')
box(8.6, 2.4, 'One-tap equalizer\nY / H_hat')
box(6.5, 2.4, 'QAM demapper\n+ BER / MSE')

# Y من Remove CP للـ estimator (نازل من يمين الصندوق)
arrow((11.2, 4.15), (11.2, 3.35))
ax.text(11.28, 3.7, 'Y', fontsize=8, color=EC)
# Y للـ equalizer: من تحت Remove CP، يمين لشمال، ينزل على الـ equalizer
line((10.9, 4.15), (10.9, 3.75)); line((10.9, 3.75), (9.5, 3.75)); arrow((9.5, 3.75), (9.5, 3.35))
ax.text(10.2, 3.82, 'Y', fontsize=8, color=EC)
# known pilots للـ estimator (سهم مستقل من فوق يمين)
ax.text(12.0, 3.95, 'known\npilots', fontsize=7, color='#8a5a00', ha='center')
arrow((12.0, 3.78), (12.0, 3.2), color='#8a5a00'); line((12.0, 3.2), (11.55, 3.2), color='#8a5a00')
arrow((11.6, 3.2), (11.56, 3.2), color='#8a5a00')
# estimator -> equalizer -> demapper
arrow((10.65, 2.85), (10.45, 2.85)); arrow((8.55, 2.85), (8.35, 2.85))

# فرع الـ radar
box(10.7, 0.4, 'Divide Y / X\n(remove data)', '#e3f2e3')
box(8.6, 0.4, 'IFFT (range) +\nFFT (Doppler)', '#e3f2e3')
box(6.5, 0.4, 'Range-Doppler map\n-> targets', '#e3f2e3')
line((12.55, 4.65), (13.1, 4.65)); line((13.1, 4.65), (13.1, 0.85)); arrow((13.1, 0.85), (12.55, 0.85))
ax.text(12.7, 4.72, 'Y', fontsize=8, color=EC)
arrow((10.65, 0.85), (10.45, 0.85)); arrow((8.55, 0.85), (8.35, 0.85))
ax.text(0.2, 1.8, 'Orange: channel estimation (Parts A.4 / C)\nGreen: ISAC radar branch (D2); X = transmitted symbols',
        fontsize=9, color='#444')
plt.savefig('figures/fig1_block_diagram.png', dpi=170, bbox_inches='tight')
plt.show()
