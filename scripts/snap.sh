# snap.sh NAME: write the difference with the previous snapshot of src/fixes to patches/NAME.patch. Makes no commits.
cd <review>/src/fixes
prev=$(cat ../../patches/.last-tree 2>/dev/null || git rev-parse 'ab1d3a1^{tree}')
git add -A && tree=$(git write-tree)
git diff --binary $prev $tree > ../../patches/$1.patch
echo $tree > ../../patches/.last-tree; git diff --stat $prev $tree
