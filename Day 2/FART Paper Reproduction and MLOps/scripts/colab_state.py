"""Persist work that is NOT in git between Google Colab sessions using Google Drive.

  python scripts/colab_state.py save      # end of every session
  python scripts/colab_state.py restore   # start of every session after cloning
"""
import argparse
import shutil
from pathlib import Path

ITEMS = ["mlflow.db", "mlruns", ".dvc/cache", "models", "data/raw", "data/prepared", "metrics"]
DEFAULT_DRIVE = "/content/drive/MyDrive/ticketrouter_state"


def copy(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["save", "restore"])
    ap.add_argument("--drive", default=DEFAULT_DRIVE, help="state folder on Google Drive")
    args = ap.parse_args()
    repo, drive = Path("."), Path(args.drive)
    src, dst = (repo, drive) if args.action == "save" else (drive, repo)
    done = [item for item in ITEMS if copy(src / item, dst / item)]
    print(f"{args.action}: {', '.join(done) if done else 'nothing to copy'}  ({src.resolve()} -> {dst.resolve()})")


if __name__ == "__main__":
    main()
