"""Graph simulation, centrality and experiment utilities."""
from importlib.util import find_spec
from pathlib import Path

# The local figure package is optional and excluded from version control.
LOCAL_PLOTS = (
    (Path(__file__).resolve().parent.parent / "plot" / "figures.py").is_file()
    and find_spec("matplotlib") is not None
)
