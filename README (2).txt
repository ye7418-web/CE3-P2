# CE3 Project 2 — 5G-NR-style OFDM link with AI channel estimation

ECE402 / ECE502 Communications Engineering 3, Fall 2026, Ahram Canadian University.

**Team:** Amr Salah Helmy (52210098) · Yehia Ehab (52210071) · Mohammed Emad (52210035) · Mohammed Mosaad (52210109)

The project builds a CP-OFDM / DFT-s-OFDM link from scratch in Python, validates it against closed-form
BER theory, compares LS, LMMSE and a CNN channel estimator, and reuses the same waveform as an ISAC
range-Doppler sensor. Everything is written with NumPy and SciPy only: no communications toolbox and no
deep-learning framework, so every block of the chain is visible in the code.

## Requirements

Python 3.11 with `numpy`, `scipy` and `matplotlib`:

```
python -m pip install numpy scipy matplotlib
```

## Files

| File | What it does | Report |
| --- | --- | --- |
| `ofdm.py` | OFDM core: NR numerology, QAM mapper and demapper, CP-OFDM modulator and demodulator, AWGN channel. | Sections 2–3 |
| `channels.py` | TDL-A to TDL-D tapped-delay-line channel models, Doppler shifts and the Rayleigh bound. | Section 3 |
| `milestone.py` | First validation milestone: BER over AWGN and with perfect channel knowledge on TDL-C, against closed-form theory. | Fig. 2a, 2b |
| `estimators.py` | Comb pilots, LS and LMMSE channel estimation, BER and MSE against SNR on seen and unseen channels. | Fig. 3 |
| `waveform.py` | Waveform study: CP-OFDM against DFT-s-OFDM and the cyclic-prefix length sweep. | Section 4 |
| `extras.py` | PAPR CCDF and the carrier-frequency-offset study (BER curves and received constellations). | Fig. 4, A2, A3 |
| `cnn_est.py` | CNN channel estimator written directly in NumPy; trained on TDL-A and TDL-C, tested on TDL-B and TDL-D. Saves the trained weights to `cnn_est.pt`. | Fig. 5, Table II |
| `isac.py` | ISAC extension: range-Doppler map produced from the same OFDM waveform. | Fig. 6 |
| `isac_res.py` | Range and velocity resolution sweep; prints the resolution cells and the dip depths between peaks. | Section 6.2 |
| `block_diagram.py` | Draws the block diagram of the link. | Fig. 1 |
| `run_all.py` | Runs every experiment in order with fixed seeds. | — |

`cnn_est.pt` is the trained CNN weights saved by `cnn_est.py`; `figures/` holds the generated plots.

## How to run

Every experiment is a separate script, so one command reproduces one figure:

```
python run_all.py
```

or one experiment at a time:

```
python ofdm.py
python milestone.py
python estimators.py
python waveform.py
python extras.py
python cnn_est.py
python isac.py
python isac_res.py
python block_diagram.py
```

`run_all.py` sets the Matplotlib backend to `Agg`, so it runs without opening windows and writes every
figure into `figures/`. Seeds are fixed inside each script, so the figures and the numbers in the report
reproduce exactly. `run_all.py cnn_est.py` skips the CNN training, which is the slowest step.
