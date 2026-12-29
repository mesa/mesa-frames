#!/bin/bash
# Run the suite of src/fixes in both environments, four parts at a time. Usage: runtests.sh [locked|new|both] [extra pytest args]
# "new" has no beartype: the 3 tests that expect its errors are deselected there.
R=<review>; T=${TREE:-fixes}
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 SKIP_PG_TESTS=true
cd <review>/src/$T
O=$(mktemp -d); W=$1; shift
one(){ # name python tc path files...
  n=$1 py=$2 tc=$3 pp=$4; shift 4
  PYTHONPATH="$pp" MESA_FRAMES_RUNTIME_TYPECHECKING=$tc $py -m pytest -q -p no:cacheprovider --basetemp "$O/$n" "$@" > "$O/$n.txt" 2>&1; }
L=<home>/Documents/GitHub/mesa-frames/.venv/Scripts/python.exe
rest=$(ls tests/test_*.py | grep -v "test_grid\|test_datacollector\|_cli")
if [ "$W" != new ]; then
  one locked-grid $L 1 $R/src/$T tests/test_grid.py "$@" & one locked-dc $L 1 $R/src/$T tests/test_datacollector.py "$@" &
  one locked-cli $L 1 $R/src/$T $(ls tests/*_cli.py) "$@" & one locked-rest $L 1 $R/src/$T $rest "$@" & wait
fi
if [ "$W" != locked ]; then
  P="$R/src/$T;$R/scripts/core-review/stubs;$R/scripts/fixes-stubs"
  one new-grid python 0 "$P" tests/test_grid.py "$@" & one new-dc python 0 "$P" tests/test_datacollector.py --deselect tests/test_datacollector.py::TestDataCollector::test__init__ "$@" &
  one new-rest python 0 "$P" $rest --deselect tests/test_agentsetregistry.py::TestAgentSetRegistry::test_contains --deselect tests/test_agentsetregistry.py::TestAgentSetRegistry::test_keys "$@" & wait
fi
for f in $O/*.txt; do echo "== $(basename $f .txt): $(tail -1 $f)"; grep -E "^(FAILED|ERROR|E  )" $f | cut -c1-220 | head -${LINES_MAX:-12}; done
