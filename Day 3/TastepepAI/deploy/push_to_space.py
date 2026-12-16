"""Optional: deploy the @champion TastePepAI model to a Hugging Face Docker Space.

  export HF_TOKEN=hf_...
  python -m deploy.push_to_space --space <hf-username>/tastepepai-platform [--dry-run]
"""
import argparse
from pathlib import Path

from huggingface_hub import HfApi

from deploy.stage import MODEL_NAME, stage

DEST = Path("build/space")
SPACE_README = """---
title: TastePepAI Platform
emoji: 🧬
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---
TastePepAI: AI platform for taste peptide de novo design (LA-VAE) and short-peptide toxicity prediction (SpepToxPred).
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", required=True, help="e.g. username/tastepepai-platform")
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    stage(DEST, args.alias)
    (DEST / "README.md").write_text(SPACE_README, encoding="utf-8")
    if args.dry_run:
        print(f"staged {DEST}/ (dry run, nothing uploaded)")
        return
    api = HfApi()
    api.create_repo(args.space, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(
        folder_path=str(DEST),
        repo_id=args.space,
        repo_type="space",
        commit_message=f"deploy {MODEL_NAME}@{args.alias}",
    )
    print(f"pushed. Build logs: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
