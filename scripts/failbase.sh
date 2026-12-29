#!/bin/bash
# failbase.sh TREE K TESTFILES...: run the current tests against the package of an earlier snapshot TREE; new tests should fail there.
R=<review>; D=$(mktemp -d); t=$1 k=$2; shift 2
cd $R/src/fixes && git -c core.autocrlf=false archive $t mesa_frames docs README.md | tar x -C $D && cp -r tests $D/ && cp pyproject.toml $D/ && cd $D
PYTHONPATH=$(cygpath -m $D) PYTHONUTF8=1 SKIP_PG_TESTS=true <home>/Documents/GitHub/mesa-frames/.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -k "$k" "$@" 2>&1 | grep -E "^(FAILED|ERROR|PASSED)|passed|failed" | cut -c1-190
