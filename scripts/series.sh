#!/bin/bash
# series.sh: turn the raw snapshots in patches/.raw into patches/N-*.patch, each formatted with ruff, plus all.patch. No commits.
R=<review>; L=<home>/Documents/GitHub/mesa-frames/.venv/Scripts/python.exe
cd $R/src/fixes; base=$(git rev-parse 'ab1d3a1^{tree}'); prev=$base; W=$(mktemp -d)
GIT_INDEX_FILE=$W/raw git read-tree $base
for f in $R/patches/.raw/*.patch; do
  p=$(basename $f .patch); GIT_INDEX_FILE=$W/raw git apply --cached $f || exit 1
  t=$(GIT_INDEX_FILE=$W/raw git write-tree); rm -rf $W/t; mkdir $W/t; git -c core.autocrlf=false archive $t | tar x -C $W/t
  files=$(git diff --name-only --diff-filter=AM $base $t -- '*.py')
  (cd $W/t; $L -m ruff check -q --fix $files; $L -m ruff format -q $files)
  cp $W/raw $W/fmt; (export GIT_INDEX_FILE=$W/fmt; for x in $files; do git update-index --cacheinfo 100644,$(git hash-object -w $W/t/$x),$x; done)
  n=$(GIT_INDEX_FILE=$W/fmt git write-tree); git diff $prev $n > $R/patches/$p.patch
  echo "$p | code:$(git diff --shortstat $prev $n -- mesa_frames) | tests:$(git diff --shortstat $prev $n -- tests) | other:$(git diff --shortstat $prev $n -- . ':!tests' ':!mesa_frames')"
  prev=$n
done
git diff $base $prev > $R/patches/all.patch; echo $prev > $R/patches/.final-tree
