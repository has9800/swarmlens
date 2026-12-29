"""Allow direct execution with python SwarmLens-GitHub.zip on a GPU host."""

import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def launch(root):
    # Keep disk access to the measured arrays separate from the report destination.
    sys.path.insert(0, str(root))
    runpy.run_path(str(root / "gpu_test.py"), run_name="__main__")


if __name__ == "__main__":
    package = Path(sys.argv[0]).resolve()
    if package.is_dir():
        launch(package)
    elif package.suffix == ".py":
        launch(package.parent)
    else:
        with TemporaryDirectory(prefix="swarmlens-") as scratch:
            with ZipFile(package) as archive:
                names = [
                    n for n in archive.namelist() if n.startswith(("swarmlens/", "examples/relay10k/"))
                ]
                archive.extractall(scratch, members=["gpu_test.py", *names])
            launch(Path(scratch))
