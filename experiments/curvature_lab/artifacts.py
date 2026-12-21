"""Small file helpers shared by the CPU experiment scripts."""

import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def temporary_output(destination):
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=path.suffix, delete=False
    ) as f:
        temp = Path(f.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def atomic(writer, destination, *args, **kwargs):
    with temporary_output(destination) as temp:
        writer(temp, *args, **kwargs)


def require(paths, stage):
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} required files missing. Run {stage} first. First missing file: {missing[0]}"
        )
