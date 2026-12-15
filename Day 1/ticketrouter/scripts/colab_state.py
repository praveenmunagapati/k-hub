"""Keep work that is NOT in git alive between Colab sessions, using Google Drive.

A Colab runtime forgets every file when it disconnects. Code goes to GitHub (git push);
everything else that matters lives here:
  mlflow.db       MLflow runs + model registry (@champion)
  mlruns/         MLflow artifacts (logged models, files)
  .dvc/cache/     DVC's copy of data and models, so `dvc repro` can skip finished stages
  models/         the latest trained model
  data/prepared/  the prepared train/test CSVs

  python scripts/colab_state.py save      # end of every session (and before a long break)
  python scripts/colab_state.py restore   # start of every session, after cloning

MLflow stores absolute paths, so always clone the repo to the same place:
/content/ticketrouter (the session notebook does this).
"""
import argparse
import shutil
from pathlib import Path

ITEMS = ["mlflow.db", "mlruns", ".dvc/cache", "models", "data/prepared"]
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
