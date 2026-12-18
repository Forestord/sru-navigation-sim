"""Get the Isaac 4.5 Go2 assets and export its 48-to-12 flat gait for navigation."""
from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

BASE_URL = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5"
ROBOT = "Isaac/IsaacLab/Robots/Unitree/Go2"
CHECKPOINT = "Isaac/IsaacLab/PretrainedCheckpoints/rsl_rl/Isaac-Velocity-Flat-Unitree-Go2-v0/checkpoint.pt"
FILES = {
    f"{ROBOT}/go2.usd": "ba171c972b987d8c8fb7157ccad2ba9c0c1fed105755d2d8af46bef96cc11c6d",
    f"{ROBOT}/Props/instanceable_meshes.usd": "2902646d0f4c13c9ecae3ac9046e32c7d18902eef9679de9829f642a15c93fb5",
    "Isaac/Props/UIElements/arrow_x.usd": "d321116a8fecfef657ac95a5392115b2bfbe7d5eeae2a74556a7037f15259132",
    CHECKPOINT: "47ccb2046ec3064257997f879c62d64217b937713c30d827883b2c2f40c50439",
}


def obtain(root: Path, name: str) -> Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        source = path
        if not path.exists():
            source = Path(temp) / path.name
            print("Fetching", name)
            subprocess.run(
                ["curl", "-fsSL", "--retry", "2", "--connect-timeout", "15", "--max-time", "240",
                 "--proto", "=https", "-o", str(source), f"{BASE_URL}/{name}"],
                check=True,
            )
        if hashlib.sha256(source.read_bytes()).hexdigest() != FILES[name]:
            raise RuntimeError(f"SHA-256 mismatch for {name}. No existing file was replaced.")
        if source != path:
            source.replace(path)
    return path


def export_gait(checkpoint: Path, output: Path):
    import torch
    from torch import nn

    # The reference checkpoint is the RSL-RL flat policy, not the SRU navigator.
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state_dict"]
    actor = nn.Sequential(
        nn.Linear(48, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(),
        nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 12),
    ).eval()
    actor.load_state_dict({k.removeprefix("actor."): v for k, v in state.items() if k.startswith("actor.")})
    with TemporaryDirectory(dir=output.parent) as temp, torch.inference_mode():
        candidate = Path(temp) / output.name
        torch.jit.script(actor).save(str(candidate))
        restored = torch.jit.load(str(candidate), map_location="cpu").eval()
        inputs = torch.linspace(-1, 1, 4 * 48).view(4, 48)
        torch.testing.assert_close(restored(inputs), actor(inputs))
        candidate.replace(output)


def main():
    root = Path(os.getenv("SRU_ASSET_ROOT", Path(__file__).resolve().parents[1] / "assets")).expanduser()
    for name in FILES:
        if name != CHECKPOINT:
            obtain(root, name)
    gait = root / "go2_flat_policy.pt"
    if gait.exists():
        print("Keeping the existing gait", gait)
    else:
        export_gait(obtain(root, CHECKPOINT), gait)
        print("Exported", gait)
    print("PASS assets")


if __name__ == "__main__":
    main()
