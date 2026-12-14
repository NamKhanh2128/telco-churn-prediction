"""Copy exactly what the Docker image needs into a folder, for hosts that build from an upload.

    python deploy/stage_app.py <folder>

The folder gets the Dockerfile, .dockerignore, requirements-api.txt, src/, api/, frontend/
and the model files (models/rf_best.joblib is not in git and must exist locally).
Used by deploy/huggingface/push_space.py and for `railway up` (see README).
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["Dockerfile", ".dockerignore", "requirements-api.txt",
         "models/rf_best.joblib", "models/metadata.json", "models/policy.json",
         "models/model_card.json", "models/config.json"]
TREES = {"src": "*.py", "api": "*.py", "frontend": "*"}


def stage(target: Path) -> list[str]:
    """Copy the image's files into target (created if needed); returns their paths."""
    paths = list(FILES)
    for folder, pattern in TREES.items():
        paths += sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / folder).rglob(pattern)
                        if p.is_file() and "__pycache__" not in p.parts)
    missing = [p for p in paths if not (ROOT / p).is_file()]
    if missing:
        sys.exit(f"Missing: {', '.join(missing)}")
    for path in paths:
        (target / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, target / path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="target folder, outside the repository")
    args = parser.parse_args()
    target = args.folder.resolve()
    if target == ROOT or ROOT in target.parents:
        sys.exit("Choose a folder outside the repository (its .gitignore would hide the model).")
    files = stage(target)
    size = sum((target / f).stat().st_size for f in files) / 1e6
    print(f"Staged {len(files)} files ({size:.1f} MB) in {target}")


if __name__ == "__main__":
    main()
