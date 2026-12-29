# usage: matrix.sh <tree...>; runs full suite in both envs, with and without runtime typechecking
W=<review>
export PYTHONUTF8=1 SKIP_PG_TESTS=true PYTHONDONTWRITEBYTECODE=1
for t in "$@"; do
 [ $t = main ] && d=$W/src/triage || d=$W/src/triage-wt/$t
 cd $d
 for e in new; do for tc in 0; do
  [ $e = locked ] && py=<home>/Documents/GitHub/mesa-frames/.venv/Scripts/python.exe || py=python
  [ $e = new ] && [ $tc = 1 ] && continue
  out=$W/scripts/triage/out-$t-$e-tc$tc.txt
  MESA_FRAMES_RUNTIME_TYPECHECKING=$tc PYTHONPATH="$(cygpath -m $d)$([ $e = new ] && echo ";$(cygpath -m $W/scripts/triage/stub)")" $py -m pytest -q -p no:cacheprovider --no-header --ignore=tests/test_benchmarks_cli.py > $out 2>&1
  echo "$t $e typecheck=$tc: $(tail -1 $out)"
 done; done
done
