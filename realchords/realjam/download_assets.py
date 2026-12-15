"""Fetch ReaLJam's own checkpoints and runtime data from the private Hugging Face repo (2026-12-15).

The server does this by itself at start-up for whatever is missing. This command is for refreshing after an
update of the repo (new voicing lookup, new checkpoint): it downloads everything again. Needs a Hugging Face login
with read access to the repo (`hf auth login`); run it from the realchords-pytorch folder.

    python -m realchords.realjam.download_assets            # only what is missing
    python -m realchords.realjam.download_assets --update   # everything, overwriting the local copies
"""
import argparse
import logging

from realchords.realjam.agent_interface import OWN_MODELS_HF_REPO, download_own_data, download_own_models


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--update", action="store_true", help="download everything again, overwriting local copies")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    n = download_own_data(force=args.update)
    models = download_own_models(force=args.update)
    print(f"From {OWN_MODELS_HF_REPO}: {n} data file(s) downloaded; models available: {', '.join(models) or 'none'}")


if __name__ == "__main__":
    main()
