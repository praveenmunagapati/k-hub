"""Deploy the @champion TastePepAI model to Render (free web service) via the `deploy` branch.

  python -m deploy.push_to_render --dry-run
  python -m deploy.push_to_render --remote https://github.com/<user>/<repo>.git
"""
import argparse
import subprocess
from pathlib import Path

from deploy.stage import MODEL_NAME, stage

DEST = Path("build/render")
RENDER_YAML = f"""services:
  - type: web
    name: {MODEL_NAME}
    runtime: docker
    plan: free
    branch: deploy
    healthCheckPath: /health
    autoDeployTrigger: commit
"""


def git(*args, cwd=DEST):
    subprocess.run(["git", *args], cwd=cwd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alias", default="champion")
    ap.add_argument("--remote", default=None, help="git URL; default = this repo's origin")
    ap.add_argument("--branch", default="deploy")
    ap.add_argument("--dry-run", action="store_true", help="stage build/render/ but do not push")
    args = ap.parse_args()

    stage(DEST, args.alias)
    (DEST / "render.yaml").write_text(
        RENDER_YAML.replace("branch: deploy", f"branch: {args.branch}"),
        encoding="utf-8",
    )
    if args.dry_run:
        print(f"staged {DEST}/ (dry run, nothing pushed)")
        return

    remote = args.remote or subprocess.run(
        ["git", "remote", "get-url", "origin"], check=True, capture_output=True, text=True
    ).stdout.strip()
    git("init", "-q")
    git("checkout", "-q", "-b", args.branch)
    git("add", "-A")
    git(
        "-c", "user.name=deploy-bot",
        "-c", "user.email=deploy@localhost",
        "commit", "-q", "-m", f"deploy {MODEL_NAME}@{args.alias}",
    )
    git("push", "--force", remote, f"{args.branch}:{args.branch}")
    print(f"pushed to {remote} branch '{args.branch}'. Render will rebuild and redeploy.")


if __name__ == "__main__":
    main()
