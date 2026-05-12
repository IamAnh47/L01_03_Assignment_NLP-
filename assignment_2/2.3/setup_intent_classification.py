"""Install dependencies for Assignment 2.3 - Clause Intent Classification."""

import subprocess
import sys


def run(cmd: str) -> None:
    print(f"\n▶ {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"❌ Failed: {cmd}")
        sys.exit(result.returncode)
    print("✔ Done")


if __name__ == "__main__":
    run("pip install scikit-learn pandas")
    # Needed only if you run --run-transformer
    run("pip install transformers torch")
    print("\n✅ Setup completed")
