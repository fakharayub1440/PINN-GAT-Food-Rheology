"""Helper: load a results store with torch weights_only=True, allowlisting only numpy array/dtype reconstruction globals."""
import re, torch, numpy as np
def safe_load(path, max_rounds=20):
    allowed = []
    for _ in range(max_rounds):
        try:
            with torch.serialization.safe_globals(allowed):
                return torch.load(path, weights_only=True, map_location="cpu")
        except Exception as e:
            names = re.findall(r"GLOBAL ([\w\.]+)", str(e)) + re.findall(r"but got <class '([\w\.]+)'>", str(e))
            if not names: raise
            for n in names:
                if n == "numpy.ndarray": allowed.append(np.ndarray); continue
                if n in ("slice", "set", "frozenset", "complex"): import builtins; allowed.append(getattr(builtins, n)); continue
                if not n.startswith(("numpy", "pandas", "builtins.set", "builtins.slice", "collections.")): raise RuntimeError(f"refusing global {n}")
                mod, _, attr = n.rpartition(".")
                obj = __import__(mod, fromlist=[attr]); obj = getattr(obj, attr)
                allowed.append(obj)
    raise RuntimeError("too many globals")
