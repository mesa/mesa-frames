"""mesa_frames must import when optional dependencies are missing."""

import os
import subprocess
import sys


def test_import_without_optional_dependencies():
    # beartype and pandas are not runtime dependencies. Setting a module to
    # None in sys.modules makes importing it raise ImportError.
    code = (
        "import sys\n"
        "for name in ('beartype', 'beartype.vale', 'beartype.claw', 'pandas'):\n"
        "    sys.modules[name] = None\n"
        "import mesa_frames\n"
        "from mesa_frames.types_ import Infinity\n"
        "assert Infinity is float\n"
    )
    env = {**os.environ, "MESA_FRAMES_RUNTIME_TYPECHECKING": "0"}
    result = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
