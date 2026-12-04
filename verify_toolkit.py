"""Offline release check. Test the source and installed artifact in separate roots."""
import base64
import csv
from email import message_from_bytes
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import zipfile

KIT = Path(__file__).resolve().parent
PACKAGE = "alignment_and_invention_kit"
PY = [sys.executable, "-B"]
WHEEL = f"{PACKAGE}-0.1.0-py3-none-any.whl"
FIGURES = ("alignment_prices.png", "invention_frontiers.png")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def command(args, env, cwd, stdin=None):
    result = subprocess.run(args, cwd=cwd, env=env, input=stdin, capture_output=True,
                            text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(f"{args}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def inspect_wheel(path):
    from importlib import metadata

    with zipfile.ZipFile(path) as archive:
        names = sorted(archive.namelist())
        base = f"{PACKAGE}-0.1.0.dist-info/"
        src = sorted(p.relative_to(KIT / "src").as_posix() for p in (KIT / "src" / PACKAGE).glob("*.py"))
        allowed = src + [base + n for n in ("METADATA", "WHEEL", "entry_points.txt",
                                             "licenses/LICENSE", "top_level.txt", "RECORD")]
        assert names == sorted(allowed), names
        assert archive.testzip() is None
        for filename in src:
            assert archive.read(filename) == (KIT / "src" / filename).read_bytes()
        assert archive.read(base + "licenses/LICENSE") == (KIT / "LICENSE").read_bytes()
        meta = message_from_bytes(archive.read(base + "METADATA"))
        assert meta["License-Expression"] == "MIT" and meta["Version"] == "0.1.0"
        deps = sorted(r for r in meta.get_all("Requires-Dist", []) if ";" not in r)
        assert deps == ["numpy>=1.24", "scipy>=1.10"], deps
        assert "alignment-invention = alignment_and_invention_kit.cli:main" in archive.read(base + "entry_points.txt").decode()
        records = list(csv.reader(io.StringIO(archive.read(base + "RECORD").decode())))
        assert sorted(row[0] for row in records) == names
        for filename, signed, size in records:
            if filename == base + "RECORD":
                assert not signed and not size
                continue
            data = archive.read(filename)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            assert signed == "sha256=" + digest and int(size) == len(data)
    return {"members": names, "runtime_dependencies": deps,
            "numerics": {d: metadata.version(d) for d in ("numpy", "scipy")}}


def run():
    with tempfile.TemporaryDirectory(prefix="check-", dir=KIT) as tmp:
        stage = Path(tmp)
        fallback = next((p / "ask-or-act/.venv/Lib/site-packages" for p in KIT.parents
                         if (p / "ask-or-act/.venv/Lib/site-packages").is_dir()), None)
        deps = [Path(sysconfig.get_path("purelib"))]
        if fallback and fallback not in deps:
            deps.append(fallback)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0",
                   PYTHONUTF8="1", PYTHONIOENCODING="utf-8", SOURCE_DATE_EPOCH="1609459200",
                   PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", TMP=str(stage), TEMP=str(stage),
                   MPLCONFIGDIR=str(stage / "mpl"), PIP_DISABLE_PIP_VERSION_CHECK="1")
        buildenv = dict(env, PYTHONPATH=os.pathsep.join(map(str, reversed(deps))))
        receipts = []
        for label in ("a", "b"):
            project = stage / label
            project.mkdir()
            for filename in ("LICENSE", "README.md", "pyproject.toml"):
                shutil.copyfile(KIT / filename, project / filename)
            shutil.copytree(KIT / "src" / PACKAGE, project / "src" / PACKAGE,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            command(PY + ["-m", "pip", "wheel", ".", "--no-index", "--no-deps",
                          "--no-build-isolation", "--no-cache-dir", "--wheel-dir", "dist"], buildenv, project)
            receipts.append(project / "dist" / WHEEL)
        assert receipts[0].read_bytes() == receipts[1].read_bytes()
        details = inspect_wheel(receipts[0])
        installed = stage / "installed"
        command(PY + ["-m", "pip", "install", "--no-index", "--no-deps", "--no-cache-dir",
                      "--no-compile", "--target", str(installed), str(receipts[0])], buildenv, stage)

        suite = stage / "suite"
        shutil.copytree(KIT / "tests", suite, ignore=shutil.ignore_patterns("__pycache__"))
        (suite / "conftest.py").write_text(
            "import os\nfrom pathlib import Path\nimport alignment_and_invention_kit as kit\n"
            "assert Path(kit.__file__).resolve().parent == Path(os.environ['EXPECTED_KIT']).resolve()\n",
            encoding="utf-8")
        counts = {}
        for label, location in [("source", KIT / "src"), ("installed", installed)]:
            runtime = dict(env, PYTHONPATH=os.pathsep.join(map(str, [location, *deps])),
                           EXPECTED_KIT=str(location / PACKAGE))
            out = command(PY + ["-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp",
                                str(stage / ("pytest-" + label)), str(suite)], runtime, stage)
            m = re.search(r"(\d+) passed\b", out)
            assert m and int(m[1]) >= 100 and not re.search(r"\d+ (skipped|failed|xfailed|xpassed)", out), out
            counts[label] = int(m[1])
            command(PY + [str(KIT / "examples/paired_checks.py")], runtime, stage)
            for lang in ("README.md", "README_CN.md"):
                blocks = re.findall(r"```python\n(.*?)\n```", (KIT / lang).read_text(encoding="utf-8"), re.S)
                assert blocks
                for index, block in enumerate(blocks):
                    output = command(PY + ["-c", block], runtime, stage)
                    if index == 0:
                        assert output.splitlines() == ["0.4 0.571", "0.533"], output
        assert counts["source"] == counts["installed"]
        executable = "alignment-invention.exe" if os.name == "nt" else "alignment-invention"
        launchers = list(installed.rglob(executable))
        assert len(launchers) == 1, launchers
        out = command([str(launchers[0]), "deployment", "4", "2", "1"], runtime, stage)
        assert abs(json.loads(out)["joint_risk"] - 3 / 8) < 1e-12
        from PIL import Image
        pngs = {}
        for label in ("a", "b"):
            folder = stage / ("figures-" + label)
            command(PY + [str(KIT / "make_figures.py"), "--out-dir", str(folder)], runtime, stage)
            for name in FIGURES:
                img = folder / name
                assert img.read_bytes() == (KIT / "assets" / name).read_bytes(), name
                with Image.open(img) as pic:
                    assert all(abs(d - 300) < .1 for d in pic.info["dpi"])
                    pngs[name] = {"sha256": sha(img.read_bytes()), "pixels": list(pic.size), "dpi": 300}
        dist = KIT / "dist"
        dist.mkdir(exist_ok=True)
        shutil.copyfile(receipts[0], dist / WHEEL)
        result = dict(wheel=WHEEL, wheel_sha256=sha(receipts[0].read_bytes()),
                      two_clean_builds_identical=True, tests=counts, figures=pngs,
                      installed_console_entry_point=True, **details)
    (KIT / "release_check.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{counts['installed']} tests each on source and installed wheel; {result['wheel_sha256']}")


if __name__ == "__main__":
    run()
