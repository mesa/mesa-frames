export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 SKIP_PG_TESTS=true
R=<review>; S=$R/src; ST=$R/scripts/core-review/stubs; V="<home>/Documents/GitHub/mesa-frames/.venv/Scripts/python.exe"
T="tests/test_agentset.py tests/test_agentsetregistry.py tests/test_mixin.py tests/test_model.py"
run(){ echo "== $1"; (cd "$S/$2"; PYTHONPATH="$S/$2;$5" MESA_FRAMES_RUNTIME_TYPECHECKING=$4 "$3" -m pytest -q -p no:cacheprovider $6 2>&1 | grep -E "^(FAILED|ERROR)|passed|failed|error" | cut -c1-170 | tail -${7:-12}); }
run "main locked tc=1" core-review "$V" 1 "" "$T"
run "main locked tc=0" core-review "$V" 0 "" "$T"
run "combo locked tc=1" core-review-combo "$V" 1 "" "$T"
run "combo new tc=0" core-review-combo python 0 "$ST" "$T"
run "combo new tc=0, no registry file" core-review-combo python 0 "$ST" "tests/test_agentset.py tests/test_mixin.py tests/test_model.py tests/test_grid.py"
run "main210 new tc=0" core-review-210 python 0 "$ST" "tests/test_agentset.py tests/test_mixin.py tests/test_model.py" 4
echo "== coverage"; (cd $S/core-review; COVERAGE_FILE=/tmp/cov_core PYTHONPATH="$S/core-review" MESA_FRAMES_RUNTIME_TYPECHECKING=0 "$V" -m pytest -q -p no:cacheprovider tests --ignore=tests/test_benchmarks_cli.py --ignore=tests/test_sugarscape_mesa_cli.py --cov=mesa_frames --cov-report=term-missing 2>&1 | tail -30 | cut -c1-260)
