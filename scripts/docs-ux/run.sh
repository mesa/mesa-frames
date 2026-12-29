#!/bin/bash
# usage: run.sh <1|1f|2f|m4> script args ; 1=locked env+main, 1f=locked+main+4 PRs, 2=new env+main, 2f=new env+main+4 PRs (+boto3/psycopg2 stubs), m4=Mesa 4 main
R=<review>
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
V=<home>/Documents/GitHub/mesa-frames/.venv/Scripts/python.exe
e=$1; shift
case $e in
1) PYTHONPATH=$R/src/docs-ux $V "$@";;
1f) PYTHONPATH=$R/src/docs-ux-fixed $V "$@";;
2) PYTHONPATH="$R/src/docs-ux;$R/scripts/docs-ux/stubs" python "$@";;
2f) PYTHONPATH="$R/src/docs-ux-fixed;$R/scripts/docs-ux/stubs" python "$@";;
m4) PYTHONPATH=$R/src/mesa python "$@";;
esac
