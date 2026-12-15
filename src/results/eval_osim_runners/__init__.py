import pkgutil, importlib

REGISTRY = {}  # maps dataset name -> run_batch callable

# Discover modules in this package
for finder, name, ispkg in pkgutil.iter_modules(__path__):
    # Convention: <dataset>_runner.py exposes run_batch(cmd, model)
    if not name.endswith("_runner"):
        continue
    mod = importlib.import_module(f"{__name__}.{name}")
    dataset = name.removesuffix("_runner")
    fn = getattr(mod, "run_batch", None)
    if callable(fn):
        REGISTRY[dataset] = fn

def available_datasets():
    return sorted(REGISTRY.keys())
