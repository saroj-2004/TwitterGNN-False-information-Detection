#!/usr/bin/env python3
"""
apply_update.py — installer for the HYBRID (GCN+GAT / ASAG) upgrade.

Adds a third propagation backbone — a per-node adaptive blend of GCN and GAT
(the Adaptive Structural-Attentional Gate, ASAG) — alongside your existing GCN
and GAT, so you can compare all three on identical features. Optimal params are
hardcoded.

USAGE
-----
1. Unzip this package anywhere INSIDE your twitterGNN project root (the folder
   that contains model.py, trainer.py, main.py, data_loader.py). You'll now have
   `apply_update.py` and an `update/` folder next to your project files.
2. From the project root, run:

       python apply_update.py

   It backs up your current model.py / trainer.py / main.py into
   backup_<timestamp>/ and installs the new model.py, trainer.py, main.py,
   selftest.py. data_loader.py is UNCHANGED (same 16 struct + 12 global features).
3. Verify wiring (no data / BERT needed):

       python selftest.py

4. Train / compare:

       python main.py   # pick dataset -> GCN, GAT, HYBRID, or "Compare ALL THREE"

Options:
    python apply_update.py --dry-run     # show actions, change nothing
    python apply_update.py --dest PATH   # install into PATH instead of CWD
"""
import argparse, os, shutil, sys
from datetime import datetime

NEW_FILES = ["model.py", "trainer.py", "main.py", "selftest.py"]
BACKUP_TARGETS = ["model.py", "trainer.py", "main.py"]
ANCHORS = ["main.py", "model.py", "trainer.py", "data_loader.py"]


def main() -> int:
    ap = argparse.ArgumentParser(description="Install the HYBRID (ASAG) upgrade.")
    ap.add_argument("--dest", default=".")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    update_dir = os.path.join(here, "update")
    dest = os.path.abspath(args.dest)

    if not os.path.isdir(update_dir):
        print(f"ERROR: 'update/' folder not found next to this script ({update_dir})."); return 1
    for f in NEW_FILES:
        if not os.path.isfile(os.path.join(update_dir, f)):
            print(f"ERROR: update/{f} missing from package."); return 1

    if not any(os.path.isfile(os.path.join(dest, a)) for a in ANCHORS):
        print(f"WARNING: none of {ANCHORS} found in {dest}.")
        print("         Run this from your twitterGNN project root (or use --dest).")
        if input("Continue anyway? [y/N]: ").strip().lower() not in {"y", "yes"}:
            print("Aborted."); return 0

    backup_dir = os.path.join(dest, f"backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    to_backup = [f for f in BACKUP_TARGETS if os.path.isfile(os.path.join(dest, f))]

    print("\nPlan\n----")
    print(f"  Project root : {dest}")
    print(f"  Back up      : {', '.join(to_backup) or '(nothing existing)'}"
          + (f"  ->  {os.path.basename(backup_dir)}/" if to_backup else ""))
    print(f"  Install      : {', '.join(NEW_FILES)}")
    print(f"  Unchanged    : data_loader.py (features stay identical)")

    if args.dry_run:
        print("\n[dry-run] No changes made."); return 0

    if to_backup:
        os.makedirs(backup_dir, exist_ok=True)
        for f in to_backup:
            shutil.copy2(os.path.join(dest, f), os.path.join(backup_dir, f))
        print(f"\nBacked up {len(to_backup)} file(s) to {backup_dir}")

    for f in NEW_FILES:
        shutil.copy2(os.path.join(update_dir, f), os.path.join(dest, f))
    print(f"Installed {len(NEW_FILES)} file(s) into {dest}")

    print("\nDone ✅\nNext:")
    print("  python selftest.py     # verify GCN + GAT + HYBRID wiring (no data needed)")
    print("  python main.py         # pick dataset, then GCN / GAT / HYBRID / Compare ALL THREE")
    print("\nTo revert: copy the files from backup_* back into the root.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
