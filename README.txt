# CE3 Project 2 - 5G-NR-style OFDM link with AI channel estimation

ECE402/502 Communications Engineering 3, Fall 2026, Ahram Canadian University.

Team members: Amr Salah Helmy (52210098), Yehia Ehab (52210071), Mohammed Emad (52210035), Mohammed Mosaad (52210109).

## Requirements

Python 3.11 with `numpy`, `scipy` and `matplotlib`. The CNN estimator is written directly in NumPy, so no
deep-learning framework is needed.

```
py -m pip install numpy scipy matplotlib
```

## Files

| File | What it does | Report |
| --- | --- | --- |
| `odfm_lib.py` | Shared library: NR numerology, QAM mapper, OFDM transmitter and receiver, TDL-A to TDL-D tap tables, comb pilots, LS and LMMSE estimators, closed-form BER curves. | Sections 2-5 |
| `p2_step1_awgn.py` | OFDM over AWGN, QPSK / 16-QAM / 64-QAM against theory. | Fig. A1 |
| `p2_step2_tdlc.py` | Perfect-CSI TDL-C BER against the Rayleigh bound, 30 and 300 ns, 3 and 120 km/h. | Fig. 2 |
| `p2_step3_est.py` | Comb pilots, LS and LMMSE, BER and MSE against SNR, seen and unseen channels. | Fig. 3 |
| `p2_step4_papr_cfo.py` | PAPR CCDF, carrier-offset constellation and BER. | Fig. 4, A2, A3 |
| `p2_step5_cnn.py` | CNN estimator trained on TDL-A and TDL-C, tested on TDL-B and TDL-D. | Fig. 5, Table II |
| `p2_step6_isac.py` | Range-Doppler map and range-resolution check. | Fig. 6, A4 |
| `isac_res.py` | Resolution and separation sweep, prints the range and velocity cells and the dip depths. | Section 6.2 |
| `block_diagram.py` | Draws the block diagram of the link. | Fig. 1 |

## How to run

Every experiment is a separate script that imports the shared library, so one command reproduces one figure:

```
py p2_step1_awgn.py
py p2_step2_tdlc.py
py p2_step3_est.py
py p2_step4_papr_cfo.py
py p2_step5_cnn.py
py p2_step6_isac.py
py isac_res.py
py block_diagram.py
```

Each script prints its numbers to the console and saves its figure as a PNG in the same folder. The random
seeds are fixed, so every run reproduces the same figures.
