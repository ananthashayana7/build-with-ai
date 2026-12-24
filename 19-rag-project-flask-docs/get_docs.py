"""Download Flask's real documentation (BSD-3 licensed) from PyPI into a folder.

python get_docs.py 3.1.0 docs    # the docs as they were in Flask 3.1.0
python get_docs.py 3.1.1 docs    # later: update the same folder to Flask 3.1.1
"""
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

SKIP = {"changes.rst", "license.rst", "contributing.rst"}   # changelog and legal pages


def get_docs(version, folder):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "--no-binary", ":all:",
                        f"flask=={version}", "-d", tmp, "-q"], check=True)
        with tarfile.open(next(Path(tmp).glob("flask-*.tar.gz"))) as tar:
            tar.extractall(tmp, filter="data")
        src = Path(tmp) / f"flask-{version}" / "docs"
        out = Path(folder)
        out.mkdir(exist_ok=True)
        for old in out.glob("*.rst"):
            old.unlink()
        for page in sorted(src.rglob("*.rst")):
            if page.name not in SKIP:
                name = str(page.relative_to(src)).replace("/", "__")   # patterns/caching.rst -> patterns__caching.rst
                shutil.copy(page, out / name)
    print(f"Flask {version} docs: {len(list(Path(folder).glob('*.rst')))} pages in {folder}/")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python get_docs.py 3.1.0 docs")
    get_docs(sys.argv[1], sys.argv[2])
