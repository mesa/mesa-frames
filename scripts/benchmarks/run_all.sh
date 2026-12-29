# Every set twice: the second pass only runs what was disturbed in the first.
PY=<home>/Documents/GitHub/mesa-frames/.venv/Scripts/python.exe
export PYTHONUTF8=1
for s in "raw.csv 1 small" "raw.csv 1 large" "raw_paths.csv 2 paths" "raw.csv 3 small" "raw.csv 1 large" "raw_paths.csv 2 paths"; do $PY harness.py $s >> harness.log 2>&1; done
for s in "raw.csv 3 release" "raw.csv 3 million" "raw.csv 3 release" "raw.csv 3 million"; do $PY harness.py $s >> harness.log 2>&1; done
