#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ============================================================================
#  context.py  ---  Codebase Context Generator (for AI agents)
# ----------------------------------------------------------------------------
#  Walks the whole project and writes a single, detailed `context.txt` that an
#  AI agent can read to fully understand this codebase: structure, source code,
#  data layout, and binary/model artifacts.
#
#  It is NOT meant for pretty human reading -- it favors completeness and
#  explicit machine-parseable delimiters over aesthetics.
#
#  USAGE:
#       python context.py                 # scans the folder the script is in
#       python context.py "D:\myProject"  # scans a given folder
#       python context.py . -o ctx.txt    # custom output file
#
#  Just drop this file in your project root and run it.
# ============================================================================

import os
import sys
import io
import time
import hashlib
import argparse

# ---------------------------------------------------------------------------
# CONFIGURATION  (tweak these lists to taste)
# ---------------------------------------------------------------------------

# Directories skipped ENTIRELY (never entered). Case-insensitive.
EXCLUDE_DIRS = {
    ".claude", "__pycache__", ".venv", "venv", ".git", "node_modules",
    ".idea", ".vscode", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    "dist", "build", ".egg-info",
}

# Directories where we only SAMPLE a few files instead of dumping all of them
# (great for massive data dumps like the Twitter trees). Case-insensitive.
# Recursion still happens, but every folder AT/UNDER these names is sampled.
SAMPLE_DIRS = {"twitter15", "twitter16", "tree"}
SAMPLE_MAX_FILES = 3          # how many files to actually show inside a sampled dir
SAMPLE_MAX_BYTES = 2000       # per-file preview cap inside sampled dirs

# File extensions treated as TEXT -> full contents get dumped.
TEXT_EXTS = {
    ".py", ".md", ".txt", ".toml", ".cfg", ".ini", ".json", ".yaml", ".yml",
    ".csv", ".tsv", ".html", ".htm", ".css", ".js", ".ts", ".sh", ".bat",
    ".ps1", ".sql", ".xml", ".env", ".gitignore", ".lock", ".rst",
    ".c", ".h", ".cpp", ".java", ".r", ".pl", ".pro",
}

# File extensions treated as BINARY -> only metadata (size, hash) is recorded.
BINARY_EXTS = {
    ".pkl", ".pickle", ".zip", ".gz", ".tar", ".7z", ".rar",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".pdf",
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".svg",
    ".pt", ".pth", ".bin", ".onnx", ".h5", ".ckpt", ".safetensors",
    ".npy", ".npz", ".db", ".sqlite", ".exe", ".dll", ".so",
    ".mp3", ".mp4", ".wav", ".mov",
}

# Files matched by exact name (case-insensitive) treated as text even w/o ext.
TEXT_NAMES = {"readme", "license", "dockerfile", "makefile", ".python-version"}

# Don't dump text files bigger than this (bytes); show a truncated preview.
MAX_TEXT_BYTES = 200_000      # 200 KB per file

# The output file name (skipped from the scan so it never reads itself).
DEFAULT_OUTFILE = "context.txt"

# Also skip these individual files by name (case-insensitive).
EXCLUDE_FILES = {"context.txt", "tree.txt"}

# ---------------------------------------------------------------------------
# INTERNALS
# ---------------------------------------------------------------------------

SECTION = "=" * 78
SUB     = "-" * 78


def human_size(n):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.0f}{unit}" if unit == "B" else f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}PB"


def file_sha1(path, chunk=65536):
    h = hashlib.sha1()
    try:
        with open(path, "rb") as f:
            while True:
                b = f.read(chunk)
                if not b:
                    break
                h.update(b)
    except OSError:
        return "unreadable"
    return h.hexdigest()[:12]


def classify(path):
    """Return 'text', 'binary', or 'unknown' for a file path."""
    name = os.path.basename(path).lower()
    stem, ext = os.path.splitext(name)
    if ext in TEXT_EXTS or name in TEXT_NAMES or stem in TEXT_NAMES:
        return "text"
    if ext in BINARY_EXTS:
        return "binary"
    return "unknown"


def is_excluded_dir(name):
    return name.lower() in EXCLUDE_DIRS


def is_sample_dir(name):
    return name.lower() in SAMPLE_DIRS


def read_text(path, cap):
    """Read up to `cap` bytes of a text file, decoded leniently."""
    try:
        with open(path, "rb") as f:
            raw = f.read(cap + 1)
        truncated = len(raw) > cap
        raw = raw[:cap]
        text = raw.decode("utf-8", errors="replace")
        return text, truncated
    except OSError as e:
        return f"<<could not read: {e}>>", False


def count_lines(path):
    try:
        with open(path, "rb") as f:
            return sum(1 for _ in f)
    except OSError:
        return -1


# ---------------------------------------------------------------------------
# TREE BUILDER
# ---------------------------------------------------------------------------

def build_tree(root, out):
    out.write(f"{SECTION}\n")
    out.write("SECTION 1 :: DIRECTORY TREE\n")
    out.write(f"{SECTION}\n")
    out.write(f"{os.path.abspath(root)}\n")

    def walk(path, prefix):
        try:
            entries = sorted(os.scandir(path), key=lambda e: (e.is_file(), e.name.lower()))
        except OSError:
            return
        dirs  = [e for e in entries if e.is_dir()  and not is_excluded_dir(e.name)]
        files = [e for e in entries if e.is_file() and e.name.lower() not in EXCLUDE_FILES]

        sampled = is_sample_dir(os.path.basename(path))
        shown_files = files[:SAMPLE_MAX_FILES] if sampled else files

        for f in shown_files:
            out.write(f"{prefix}|-- {f.name}\n")
        if sampled and len(files) > SAMPLE_MAX_FILES:
            out.write(f"{prefix}|-- ... ({len(files) - SAMPLE_MAX_FILES} more files hidden)\n")

        for d in dirs:
            out.write(f"{prefix}+-- [{d.name}]\n")
            walk(d.path, prefix + "    ")

    walk(root, "")
    out.write("\n")


# ---------------------------------------------------------------------------
# CONTENT DUMPER
# ---------------------------------------------------------------------------

def dump_contents(root, out):
    out.write(f"{SECTION}\n")
    out.write("SECTION 2 :: FILE CONTENTS\n")
    out.write("  text  -> full source dumped (large files truncated)\n")
    out.write("  data  -> sampled files inside Twitter15/Twitter16/tree etc.\n")
    out.write("  bin   -> metadata only (size + sha1), contents skipped\n")
    out.write(f"{SECTION}\n\n")

    stats = {"text": 0, "binary": 0, "sampled": 0, "skipped": 0, "bytes": 0}

    def rel(p):
        return os.path.relpath(p, root).replace("\\", "/")

    def walk(path):
        try:
            entries = sorted(os.scandir(path), key=lambda e: (e.is_file(), e.name.lower()))
        except OSError:
            return
        dirs  = [e for e in entries if e.is_dir()  and not is_excluded_dir(e.name)]
        files = [e for e in entries if e.is_file() and e.name.lower() not in EXCLUDE_FILES]

        sampled = is_sample_dir(os.path.basename(path))
        use_files = files[:SAMPLE_MAX_FILES] if sampled else files

        for f in use_files:
            try:
                size = f.stat().st_size
            except OSError:
                size = -1
            stats["bytes"] += max(size, 0)
            kind = classify(f.path)

            out.write(f"{SUB}\n")
            out.write(f"FILE: {rel(f.path)}\n")
            out.write(f"SIZE: {human_size(size)} ({size} bytes)")

            if sampled:
                # Data-sample mode: short preview only, regardless of type.
                out.write("  | MODE: data-sample\n")
                stats["sampled"] += 1
                if kind == "binary":
                    out.write(f"SHA1: {file_sha1(f.path)}  [binary preview skipped]\n\n")
                else:
                    text, trunc = read_text(f.path, SAMPLE_MAX_BYTES)
                    out.write(f"LINES: {count_lines(f.path)}\n")
                    out.write(">>> BEGIN PREVIEW\n")
                    out.write(text)
                    if not text.endswith("\n"):
                        out.write("\n")
                    out.write(">>> END PREVIEW")
                    out.write(" (truncated)\n\n" if trunc else "\n\n")
                continue

            if kind == "binary":
                out.write("  | TYPE: binary\n")
                out.write(f"SHA1: {file_sha1(f.path)}  [contents skipped]\n\n")
                stats["binary"] += 1
            elif kind == "text":
                lines = count_lines(f.path)
                out.write(f"  | TYPE: text | LINES: {lines}\n")
                text, trunc = read_text(f.path, MAX_TEXT_BYTES)
                out.write(">>> BEGIN FILE\n")
                out.write(text)
                if not text.endswith("\n"):
                    out.write("\n")
                out.write(">>> END FILE")
                out.write(" (TRUNCATED — file exceeds cap)\n\n" if trunc else "\n\n")
                stats["text"] += 1
            else:
                # Unknown: try a tiny text sniff; if it looks binary, skip.
                text, trunc = read_text(f.path, 4096)
                if "\x00" in text:
                    out.write("  | TYPE: unknown/binary\n")
                    out.write(f"SHA1: {file_sha1(f.path)}  [contents skipped]\n\n")
                    stats["binary"] += 1
                else:
                    lines = count_lines(f.path)
                    out.write(f"  | TYPE: unknown/text | LINES: {lines}\n")
                    full, ftrunc = read_text(f.path, MAX_TEXT_BYTES)
                    out.write(">>> BEGIN FILE\n")
                    out.write(full)
                    if not full.endswith("\n"):
                        out.write("\n")
                    out.write(">>> END FILE")
                    out.write(" (TRUNCATED)\n\n" if ftrunc else "\n\n")
                    stats["text"] += 1

        for d in dirs:
            walk(d.path)

    walk(root)
    return stats


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Generate an AI-readable codebase context file.")
    ap.add_argument("root", nargs="?", default=".", help="Project root to scan (default: current dir)")
    ap.add_argument("-o", "--out", default=DEFAULT_OUTFILE, help="Output file (default: context.txt)")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        print(f"ERROR: '{root}' is not a directory.")
        sys.exit(1)

    EXCLUDE_FILES.add(os.path.basename(args.out).lower())

    buf = io.StringIO()

    # ---- Header ----
    buf.write(f"{SECTION}\n")
    buf.write("CODEBASE CONTEXT  (auto-generated by context.py)\n")
    buf.write("Purpose: give an AI agent a complete, machine-readable view of this project.\n")
    buf.write(f"{SECTION}\n")
    buf.write(f"ROOT        : {root}\n")
    buf.write(f"GENERATED   : {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    buf.write(f"EXCLUDED    : {', '.join(sorted(EXCLUDE_DIRS))}\n")
    buf.write(f"SAMPLED     : {', '.join(sorted(SAMPLE_DIRS))}  (max {SAMPLE_MAX_FILES} files each)\n")
    buf.write(f"{SECTION}\n\n")

    # ---- Section 1: tree ----
    build_tree(root, buf)

    # ---- Section 2: contents ----
    stats = dump_contents(root, buf)

    # ---- Section 3: summary ----
    buf.write(f"{SECTION}\n")
    buf.write("SECTION 3 :: SUMMARY\n")
    buf.write(f"{SECTION}\n")
    buf.write(f"Text files dumped     : {stats['text']}\n")
    buf.write(f"Binary files (meta)   : {stats['binary']}\n")
    buf.write(f"Sampled data files    : {stats['sampled']}\n")
    buf.write(f"Approx. bytes scanned : {human_size(stats['bytes'])}\n")
    buf.write(f"{SECTION}\n")
    buf.write("END OF CONTEXT\n")

    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(buf.getvalue())

    print(f"[OK] Context written to: {os.path.abspath(args.out)}")
    print(f"     text={stats['text']}  binary={stats['binary']}  "
          f"sampled={stats['sampled']}  size={human_size(stats['bytes'])}")


if __name__ == "__main__":
    main()
