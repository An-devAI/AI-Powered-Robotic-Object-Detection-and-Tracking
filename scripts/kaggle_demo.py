"""Submit, inspect or download the two private Kaggle demo runs."""

import argparse
import json
import subprocess
from pathlib import Path

OWNER = "truongan16"
TRACKERS = ("botsort", "bytetrack")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["submit", "status", "download"])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for tracker in TRACKERS:
        slug = f"{OWNER}/robotic-vision-{tracker}-demo"
        folder = root / "outputs/kaggle" / tracker
        if args.action == "submit":
            folder.mkdir(parents=True, exist_ok=True)
            notebook = json.loads((root / "notebooks/kaggle_demo.ipynb").read_text())
            notebook["cells"][0]["source"] = [f'TRACKER = "{tracker}.yaml"\n']
            (folder / "demo.ipynb").write_text(json.dumps(notebook, indent=1))
            metadata = dict(
                id=slug,
                title=f"Robotic Vision {tracker} Demo",
                code_file="demo.ipynb",
                language="python",
                kernel_type="notebook",
                is_private=True,
                enable_gpu=True,
                enable_internet=True,
                dataset_sources=[
                    f"{OWNER}/robotic-vision-runtime",
                    "ahmedsamir1598/mot17challenge",
                ],
            )
            (folder / "kernel-metadata.json").write_text(json.dumps(metadata))
            command = [
                "kaggle",
                "kernels",
                "push",
                "-p",
                str(folder),
                "--accelerator",
                "NvidiaTeslaT4",
                "-t",
                "3600",
            ]
        elif args.action == "status":
            command = ["kaggle", "kernels", "status", slug]
        else:
            folder.mkdir(parents=True, exist_ok=True)
            command = ["kaggle", "kernels", "output", slug, "-p", str(folder / "results")]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
