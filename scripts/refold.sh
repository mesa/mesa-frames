R=<review>; cd $R/src/fixes; export PYTHONUTF8=1
prev=$(git rev-parse 'ab1d3a1^{tree}'); git read-tree -u --reset $prev
for f in $R/patches/.raw-before-review/*.patch; do n=$(basename $f .patch); k=${n%%-*}
  x=(); [ $k = 7 ] && x=(--exclude=pyproject.toml)
  git apply --3way --index "${x[@]}" $f 2>&1 | grep -iv "cleanly\|falling back\|direct app" ; git diff --name-only --diff-filter=U | grep . && { echo "conflict in $n"; exit 1; }
  python $R/scripts/refold.py $k || exit 1
  git add -A; t=$(git write-tree); git diff --binary $prev $t > $R/patches/.raw/$n.patch; prev=$t; echo $t > $R/patches/.last-tree; echo "ok $n"
done
