#!/bin/bash
# run.sh SCRIPT [args]: run it on the before and after tree, locked and new environment. TREES / ENVS narrow it down.
R=<review>
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
L=<home>/Documents/GitHub/mesa-frames/.venv/Scripts/python.exe
for t in ${TREES:-verify-merged fixes-final}; do for e in ${ENVS:-locked new}; do
  echo "##### $t $e"
  if [ $e = locked ]; then PYTHONPATH="$R/src/$t" $L "$@"; else PYTHONPATH="$R/src/$t;$R/scripts/core-review/stubs" python "$@"; fi 2>&1 | grep -v Warning
done; done
