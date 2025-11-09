# utils/io_utils.py
import os, csv
from datetime import datetime

def ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)

def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def append_csv(path: str, header: list, row: list):
    ensure_dir(os.path.dirname(path))
    file_exists = os.path.isfile(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(header)
        w.writerow(row)
