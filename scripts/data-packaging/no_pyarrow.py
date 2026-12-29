import sys
class B:
    def find_spec(s, n, p=None, t=None):
        if n.split(".")[0] == "pyarrow": raise ModuleNotFoundError(n, name=n)
sys.meta_path.insert(0, B()); import pytest; sys.exit(pytest.main(sys.argv[1:]))
