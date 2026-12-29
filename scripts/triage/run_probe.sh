W=<review>; s=$1; shift
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
for t in "$@"; do [ $t = main ] && d=$W/src/triage || d=$W/src/triage-wt/$t; d=$(cygpath -m $d)
PYTHONPATH=$d <home>/Documents/GitHub/mesa-frames/.venv/Scripts/python.exe $s
PYTHONPATH="$d;$(cygpath -m $W/scripts/triage/stub)" python $s; done
