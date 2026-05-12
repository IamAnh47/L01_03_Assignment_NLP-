"""Install / verify dependencies for Assignment 2.2 – Semantic Role Labelling.

spaCy and en_core_web_md are already installed by setup_models.py (Task 1).
This script re-checks and installs them if they are missing in a fresh
environment where Task 1 has not been set up yet.
"""

import subprocess
import sys


def run(cmd: str) -> None:
    print(f"\n▶ {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f" Failed: {cmd}")
        sys.exit(result.returncode)
    print("✔ Done")


if __name__ == "__main__":
    print("=" * 60)
    print("SETUP – Task 2.2: Semantic Role Labelling")
    print("=" * 60)

    # spaCy is the only runtime dependency for this task.
    # If setup_models.py (Task 1) was already run, this is a no-op.
    run("pip install spacy")
    run("python -m spacy download en_core_web_md")

    print("\n" + "=" * 60)
    print("   Setup complete.")
    print("   Run the extractor with:")
    print("   python srl_extractor.py --input output/clauses.txt "
          "--ner-input output/ner_results.json --output output/srl_results.json")
    print("=" * 60)
