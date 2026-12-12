"""Download a fixed, hash-verified replay cohort from official PhysioNet files."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import ssl
import tempfile
from threading import Lock
from urllib.request import urlopen

import certifi

ROOT = Path(__file__).resolve().parent
SOURCE_URL = 'https://physionet.org/files/challenge-2019/1.0.0/training/'
_DOWNLOAD_LOCK = Lock()


def ensure_demo_sources(root=ROOT, transport=urlopen):
    """Keep existing sources untouched and atomically install verified missing files."""
    root = Path(root)
    entries = json.loads((ROOT / 'web_demo_sources.json').read_text())
    context = ssl.create_default_context(cafile=certifi.where())

    def install(entry):
        target = root / entry['path']
        expected = entry['sha256']
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != expected:
                raise ValueError(f"ข้อมูลเดโมไม่ตรง SHA256 เดิม: {entry['path']}")
            return
        with transport(SOURCE_URL + entry['path'], timeout=30, context=context) as response:
            raw = response.read(2 * 1024 * 1024 + 1)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"ข้อมูลจาก PhysioNet ไม่ตรง SHA256 เดิม: {entry['path']}")
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(raw)
            os.replace(temporary, target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    with _DOWNLOAD_LOCK:
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(install, entries))
    return len(entries)
