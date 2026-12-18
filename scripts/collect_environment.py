"""Capture a shareable environment inventory without paths, hostnames or pip URLs."""
from __future__ import annotations

import importlib.metadata as metadata
import importlib.util
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def command(*args: str) -> str:
    if not shutil.which(args[0]):
        return "unavailable"
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def release(name: str, env: str, levels: int) -> str:
    # Isaac Lab's extension version differs from the VERSION at its checkout root.
    spec = importlib.util.find_spec(name)
    roots = []
    if spec and spec.origin:
        roots.extend(Path(spec.origin).resolve().parents[levels:levels + 1])
    if os.environ.get(env):
        roots.append(Path(os.environ[env]))
    for root in roots:
        if (root / "VERSION").is_file():
            return (root / "VERSION").read_text().strip()
    try:
        return "package " + metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def main():
    destination = ROOT / "environment" / "server"
    destination.mkdir(parents=True, exist_ok=True)
    os_release = platform.freedesktop_os_release().get("PRETTY_NAME", platform.system())
    toolkit = re.search(r"release [\d.]+, V([\d.]+)", command("nvcc", "--version"))
    info = {
        "OS": os_release,
        "Architecture": platform.machine(),
        "Kernel": platform.release(),
        "libc": " ".join(platform.libc_ver()),
        "Python": platform.python_version(),
        "Isaac Sim": release("isaacsim", "ISAAC_PATH", 2),
        "Isaac Lab": release("isaaclab", "ISAACLAB_PATH", 3),
        "GPU, driver, memory (MiB)": command(
            "nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"
        ),
        "CUDA toolkit (nvcc)": toolkit.group(1) if toolkit else "unavailable",
    }
    try:
        import torch
        info["PyTorch"] = torch.__version__
        info["Torch CUDA runtime"] = torch.version.cuda or "CPU build"
        info["CUDA available"] = str(torch.cuda.is_available())
    except (ImportError, OSError, RuntimeError) as exc:
        info["PyTorch import"] = type(exc).__name__
    packages = {}
    for dist in metadata.distributions():
        if dist.name and dist.version and re.fullmatch(r"[\w.+!-]+", dist.version):
            # Use the first distribution on sys.path if Kit bundles a second copy.
            key = re.sub(r"[-_.]+", "-", dist.name).lower()
            packages.setdefault(key, f"{dist.name}=={dist.version}")
    for name in ("torchvision", "numpy", "gymnasium"):
        info[name] = packages.get(name, "missing").split("==")[-1]
    for repo in (ROOT, Path(os.environ.get("LEARNING_REPO", ROOT.parent / "sru-navigation-learning"))):
        info[repo.name + " HEAD"] = command("git", "-C", str(repo), "rev-parse", "HEAD")
    report = "".join(f"{key}: {value}\n" for key, value in info.items())
    (destination / "system_info.txt").write_text(report)
    lines = ["# Version inventory only. Do not install as a requirements file."]
    lines.extend(packages[name] for name in sorted(packages))
    (destination / "requirements_local.txt").write_text("\n".join(lines) + "\n")
    print(report, end="")
    print("Inventory written to", destination)


if __name__ == "__main__":
    main()
