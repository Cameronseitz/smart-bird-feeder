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


def _preview_image(species, i):
    """Procedural placeholder frame — no reference photos needed."""
    from PIL import Image, ImageDraw  # pip install Pillow (laptop only)

    rng = random.Random(i)
    paper = (236 - rng.randint(0, 12), 224 - rng.randint(0, 12), 192 - rng.randint(0, 10))
    im = Image.new("RGB", (640, 360), paper)
    d = ImageDraw.Draw(im)
    # sky wash + perch + simple perched-bird silhouette
    d.rectangle([0, 0, 640, 150], fill=(199 - i * 3, 214 - i * 2, 206 - i * 2))
    d.rectangle([0, 300, 640, 360], fill=(122, 96, 66))
    bx, by = 250 + rng.randint(-60, 60), 150 + rng.randint(-20, 20)
    body = [(148 + (i * 37)) % 200 + 40, 110 + (i * 23) % 60, 90]
    d.ellipse([bx - 70, by - 45, bx + 70, by + 55], fill=tuple(body))
    d.ellipse([bx + 35, by - 75, bx + 95, by - 15], fill=tuple(body))
    d.polygon([(bx + 90, by - 55), (bx + 120, by - 42), (bx + 90, by - 32)], fill=(200, 90, 40))
    d.ellipse([bx + 55, by - 62, bx + 65, by - 52], fill=(20, 20, 20))
    for s in range(4):
        d.line([bx - 60 + s * 12, by + 40, bx - 80 + s * 12, by + 110],
               fill=(30, 25, 20), width=3)
    d.rectangle([0, 0, 639, 359], outline=(62, 46, 28), width=6)
    d.text((18, 316), f"PREVIEW {i:02d} — {species}", fill=(46, 33, 19))
    return im


def seed():
    BEST.mkdir(parents=True, exist_ok=True)
    CAP.mkdir(parents=True, exist_ok=True)

    for i, (sp, _, _) in enumerate(SPECIES):
        _preview_image(sp, i).save(BEST / f"preview_{i:02d}.jpg", "JPEG", quality=88)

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
