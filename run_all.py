import os, subprocess, sys

SCRIPTS = ['ofdm.py', 'milestone.py', 'estimators.py', 'waveform.py', 'isac.py', 'extras.py', 'cnn_est.py']
env = dict(os.environ, MPLBACKEND='Agg')      # من غير نوافذ رسم، الصور بتتحفظ بس

if __name__ == "__main__":
    skip = set(sys.argv[1:])                  # مثال: python run_all.py cnn_est.py  (لتخطي التدريب)
    for s in SCRIPTS:
        if s in skip:
            print('skipping', s); continue
        print('==== running', s, '====', flush=True)
        subprocess.run([sys.executable, s], env=env, check=True)
    print('Done. All figures are in the figures/ folder.')