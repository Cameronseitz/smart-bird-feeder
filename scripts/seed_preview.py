"""Seed throwaway preview visits for local dashboard UI work.

Writes ONLY to gitignored paths (data/*.db, assets/best, assets/captures),
so this never shows up in git status. Safe to run on a laptop; do NOT run
on the Pi (it would pollute the real database).

Usage:
    python scripts/seed_preview.py           # insert 10 preview visits
    python scripts/seed_preview.py --clear   # remove preview visits + files

Then:  python -c "from src.dashboard.app import app; app.run(debug=True)"
"""
import argparse
import json
import random
import shutil
import sqlite3
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DB = ROOT / "data" / "bird_feeder.db"
SRC = ROOT / "references" / "Zebra-finch-Taeniopygia-guttata-bird.webp"
BEST = ROOT / "assets" / "best"
CAP = ROOT / "assets" / "captures"

SPECIES = [
    ("Zebra Finch", 0.93, 1), ("Zebra Finch", 0.91, 1),
    ("House Sparrow", 0.89, 1), ("Northern Cardinal", 0.96, 1),
    ("Blue Jay", 0.88, 1), ("American Goldfinch", 0.94, 1),
    ("Carolina Chickadee", 0.87, 1),
    ("unknown", 0.42, 0), ("unknown", 0.55, 0),
    ("House Finch", 0.90, 1),
]


def clear():
    removed = 0
    if DB.exists():
        con = sqlite3.connect(str(DB))
        cur = con.execute("SELECT COUNT(*) FROM visits WHERE session_id LIKE 'preview_%'")
        removed = cur.fetchone()[0]
        con.execute("DELETE FROM visits WHERE session_id LIKE 'preview_%'")
        con.commit()
        con.close()
    n_files = 0
    for d in (BEST, CAP):
        if d.exists():
            for f in d.glob("*preview_*.jpg"):
                f.unlink()
                n_files += 1
    print(f"cleared {removed} preview visits + {n_files} preview files")


def seed():
    from PIL import Image  # pip install Pillow (laptop only)

    BEST.mkdir(parents=True, exist_ok=True)
    CAP.mkdir(parents=True, exist_ok=True)
    if not SRC.exists():
        sys.exit(f"reference image not found: {SRC}")

    im = Image.open(SRC).convert("RGB")
    for i in range(10):
        im.save(BEST / f"preview_{i:02d}.jpg", "JPEG", quality=88)

    now = datetime.now()
    con = sqlite3.connect(str(DB))
    con.execute("""CREATE TABLE IF NOT EXISTS visits (
        id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP, species TEXT,
        raw_species TEXT, confidence REAL, is_confident BOOLEAN,
        image_path TEXT, best_image_path TEXT, bbox_json TEXT,
        sharpness REAL, top_k_json TEXT, inference_ms REAL,
        duration_sec REAL, num_candidates INTEGER,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP)""")
    con.execute("DELETE FROM visits WHERE session_id LIKE 'preview_%'")

    for i, (sp, conf, isconf) in enumerate(SPECIES):
        day_off = [0, 0, 0, 1, 1, 2, 3, 5, 8, 12][i]
        hour = [9, 9, 8, 10, 7, 16, 9, 11, 14, 9][i]
        ts = now.replace(hour=hour, minute=0, second=0, microsecond=0) - timedelta(days=day_off)
        sess = f"preview_{i:02d}"
        best_rel = f"assets/best/preview_{i:02d}.jpg"
        for k in range(3):
            shutil.copy(BEST / f"preview_{i:02d}.jpg",
                        CAP / f"{ts.strftime('%Y%m%d_%H%M%S')}_{sess}_c{k}.jpg")
        topk = json.dumps([[sp if isconf else "House Sparrow", conf],
                           ["House Finch", round(max(0.05, conf - 0.3), 2)],
                           ["American Goldfinch", 0.08]])
        con.execute("""INSERT INTO visits (session_id, timestamp, species, raw_species,
            confidence, is_confident, image_path, best_image_path, bbox_json,
            sharpness, top_k_json, inference_ms, duration_sec, num_candidates)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (sess, ts.isoformat(sep=" "), sp, sp, conf, isconf, best_rel, best_rel,
             json.dumps({"x": 100, "y": 80, "w": 420, "h": 320}),
             round(random.uniform(900, 2200), 1), topk,
             round(random.uniform(400, 900), 1),
             round(random.uniform(2.5, 9.0), 1), 3))
    con.commit()
    total = con.execute("SELECT COUNT(*) FROM visits").fetchone()[0]
    con.close()
    print(f"seeded 10 preview visits (total rows now {total})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clear", action="store_true")
    args = ap.parse_args()
    clear() if args.clear else seed()
