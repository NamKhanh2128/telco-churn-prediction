"""Publish the web app as a Hugging Face Space (Docker SDK).

    hf auth login                     # once, with a token that has Write permission
    python deploy/huggingface/push_space.py <user>/<space-name>

Creates the Space if it does not exist, then uploads exactly what the Dockerfile
needs (deploy/stage_app.py: Dockerfile, requirements-api.txt, src/, api/, frontend/,
the model files) plus deploy/huggingface/README.md as the Space card. Files the Space no longer
needs are deleted in the same commit. models/rf_best.joblib is not in git and
must exist locally (python -m src.train --tune --with-shap).

Since July 2026 Docker Spaces need a paid plan (PRO for a personal account): creating one
on a free account fails with HTTP 402. The free deployment is on Railway (see README).
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

CARD = Path(__file__).with_name("README.md")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stage_app import stage as stage_app  # noqa: E402  (deploy/stage_app.py)


def stage(target: Path) -> list[str]:
    """The image's files (deploy/stage_app.py) plus the Space card as README.md."""
    paths = stage_app(target)
    shutil.copy2(CARD, target / "README.md")
    return paths + ["README.md"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("repo_id", help="<user or org>/<space name>, e.g. nhom3/canh-bao-roi-mang")
    parser.add_argument("--private", action="store_true", help="create the Space as private")
    args = parser.parse_args()

    api = HfApi()
    user = api.whoami()["name"]  # fails with a clear message when not logged in
    print(f"Logged in as {user}")
    api.create_repo(args.repo_id, repo_type="space", space_sdk="docker",
                    private=args.private, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        files = stage(Path(tmp))
        size = sum((Path(tmp) / f).stat().st_size for f in files) / 1e6
        print(f"Uploading {len(files)} files ({size:.1f} MB)")
        commit = api.upload_folder(folder_path=tmp, repo_id=args.repo_id, repo_type="space",
                                   delete_patterns=["*"],  # .gitattributes is always kept
                                   commit_message="Deploy the web app from the project repository")
    owner, name = args.repo_id.split("/")
    print(f"Commit: {commit.commit_url}")
    print(f"Space:  https://huggingface.co/spaces/{args.repo_id}")
    print(f"App:    https://{owner.lower()}-{name.lower().replace('_', '-').replace('.', '-')}.hf.space")
    print("The first build takes a few minutes; watch it in the Space's Logs tab.")


if __name__ == "__main__":
    main()
