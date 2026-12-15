"""Optional: deploy to a Hugging Face Docker Space.

Since mid-2026 Hugging Face requires a PRO plan for Docker Spaces on CPU Basic,
so the workshop default is Render (deploy/push_to_render.py). Use this only if
your account can run Docker Spaces.

  export HF_TOKEN=hf_...
  python -m deploy.push_to_space --space <hf-username>/ticketrouter [--dry-run]
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

from deploy.stage import stage

DEST = Path("build/space")
SPACE_README = """---
title: TicketRouter
emoji: 🎫
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---
TicketRouter: routes support tickets to a queue. fastText (Joulin et al., 2016) reimplemented in PyTorch.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, help="e.g. kmit-team3/ticketrouter")
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    stage(DEST, args.alias)
    (DEST / "README.md").write_text(SPACE_README)
    if args.dry_run:
        print(f"staged {DEST}/ (dry run, nothing uploaded)")
        return
    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(folder_path=str(DEST), repo_id=args.space, repo_type="space",
                      commit_message=f"deploy ticket-router@{args.alias}")
    print(f"pushed. Build logs: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
