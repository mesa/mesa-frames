# Development Guidelines

See the [contribution guide](../contributing.md) for how to set up the project and open a pull request.

## Runtime type checking 🔍

mesa-frames can check the types of all arguments and results while it runs, with [beartype](https://github.com/beartype/beartype). That helps to find mistakes, but makes everything slower, so don't use it for large runs or benchmarks.

It is on in the test suite, in the VS Code debugger and in VS Code's test runs. To use it for your own model, install beartype and set an environment variable:

```bash
pip install beartype
MESA_FRAMES_RUNTIME_TYPECHECKING=1 python your_model.py
```

In PowerShell:

```powershell
$env:MESA_FRAMES_RUNTIME_TYPECHECKING = 1; python your_model.py
```
