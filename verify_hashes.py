"""Check the two pre-test hash records against the released files.

research/preregistration.lock.json      single-image ACN, locked before the first test of HURSAT 2009-2015
research/preregistration-seq.lock.json  ACN-S and its comparators, locked before the second and last test

Network checkpoints and reference embeddings are in the separate models archive; pass its folder with --models.
Usage: python verify_hashes.py [--models ../acn-s-ic4-release-models]
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RENAMED = {("research/preregistration.lock.json", "research/brief.md"): "research/brief-single-image-lock.md"}


def main():
    models = Path(sys.argv[sys.argv.index("--models") + 1]) if "--models" in sys.argv else None
    bad = 0
    for lock in ("research/preregistration.lock.json", "research/preregistration-seq.lock.json"):
        rec = json.loads((HERE / lock).read_text())
        ok = skipped = 0
        for rel, h in rec["files"].items():
            rel2 = RENAMED.get((lock, rel), rel)
            large = rel.startswith(("data/models/", "experiments/results/bank_emb_"))
            p = (models / rel2) if large and models else HERE / rel2
            if not p.exists():
                skipped += 1
                continue
            if hashlib.sha256(p.read_bytes()).hexdigest() == h:
                ok += 1
            else:
                bad += 1
                print("MISMATCH", lock, rel)
        print(f"{lock} (locked {rec['locked_at']}): {ok} match, {skipped} not present")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
