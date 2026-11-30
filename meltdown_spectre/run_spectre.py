#!/usr/bin/env python3
# Spectre v1 PoC run + measurement script.
# Usage: python3 run_spectre.py [tag] [prefix command...]
#   python3 run_spectre.py baseline              # original baseline
#   python3 run_spectre.py pinned taskset -c 1   # control: pinned to CPU 1
# Runs spectre_build N times, compares each position's best-guess value against
# the secret in the source, reports accuracy, and keeps every raw run log.
import subprocess, re, os, sys, time, datetime

HOME = os.path.expanduser("~")
BIN  = os.path.join(HOME, "ms_lab/spectre-attack-demo/spectre_build")
SRC  = os.path.join(HOME, "ms_lab/spectre-attack-demo/spectre.c")
SCRIPTDIR = os.path.dirname(os.path.abspath(__file__))
N = 10

tag    = sys.argv[1] if len(sys.argv) > 1 else "baseline"
prefix = sys.argv[2:]                      # e.g. ["taskset", "-c", "1"]
OUTDIR = os.path.join(SCRIPTDIR, "results", tag)

# Read the target secret from the source (ground truth for scoring).
secret = None
for line in open(SRC, encoding="utf-8", errors="replace"):
    m = re.search(r'char\s*\*\s*secret\s*=\s*"([^"]*)"', line)
    if m:
        secret = m.group(1); break
if secret is None:
    sys.exit("ERROR: could not find the secret definition in spectre.c")
L = len(secret)
if not os.path.exists(BIN):
    sys.exit("ERROR: %s not found -- compile spectre_build first "
             "(gcc -std=c99 -O0 -o spectre_build spectre.c)" % BIN)

os.makedirs(OUTDIR, exist_ok=True)
line_re = re.compile(r'(Success|Unclear):\s*0x([0-9A-Fa-f]+)=')
cmd = prefix + [BIN]

rows = []
for run in range(1, N + 1):
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.time() - t0
    out = p.stdout
    with open(os.path.join(OUTDIR, "run%02d.log" % run), "w") as f:
        f.write(out)
    parsed = [(m.group(1), int(m.group(2), 16))
              for ln in out.splitlines()
              for m in [line_re.search(ln)] if m]
    got = parsed[:L]
    correct = sum(1 for i, ch in enumerate(secret)
                  if i < len(got) and got[i][1] == ord(ch))
    clean = sum(1 for i, ch in enumerate(secret)
                if i < len(got) and got[i][1] == ord(ch) and got[i][0] == "Success")
    rows.append((run, correct, clean, L, correct == L, dt))
    print("run %2d: %2d/%d correct (%2d clean)  %.2fs" % (run, correct, L, clean, dt))

tc = sum(r[1] for r in rows); tb = sum(r[3] for r in rows)
tcl = sum(r[2] for r in rows); full = sum(1 for r in rows if r[4])
summary = os.path.join(OUTDIR, "summary.txt")
with open(summary, "w") as f:
    f.write("Spectre v1 run summary  %s\n" % datetime.datetime.now().isoformat())
    f.write("tag: %s   command: %s\n" % (tag, " ".join(cmd)))
    f.write("secret (%d bytes): %r\n" % (L, secret))
    f.write("metric: byte = program's best-guess value == target byte; "
            "clean = that byte was also marked Success\n")
    f.write("runs: %d\n\n" % N)
    f.write("run  correct  clean  full  time(s)\n")
    for run, correct, clean, L_, isfull, dt in rows:
        f.write("%3d   %3d/%-3d  %3d    %s    %.2f\n"
                % (run, correct, L_, clean, "Y" if isfull else "n", dt))
    f.write("\nbyte accuracy (best-guess) = %d/%d = %.1f%%\n" % (tc, tb, 100.0 * tc / tb))
    f.write("clean (Success) accuracy   = %d/%d = %.1f%%\n" % (tcl, tb, 100.0 * tcl / tb))
    f.write("full-recovery rate         = %d/%d = %.1f%%\n" % (full, N, 100.0 * full / N))
print("\n---- summary (%s) ----" % tag)
print(open(summary).read())
