# services/audit.py
from pathlib import Path
import json
import hashlib
import datetime
import zipfile
from typing import Optional, Dict, Any

AUDIT_DIR = Path("logs/audit")
AUDIT_FILE = AUDIT_DIR / "audit.jsonl"
PROMPTS_DIR = Path("logs/prompts")  # optional, included in export if exists


def _ensure_dirs():
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)


def _read_last_entry() -> Optional[Dict[str, Any]]:
    if not AUDIT_FILE.exists():
        return None
    try:
        # Safe simple approach: read lines and return last non-empty JSON line
        with AUDIT_FILE.open("r", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
            for line in reversed(lines):
                s = line.strip()
                if not s:
                    continue
                try:
                    return json.loads(s)
                except Exception:
                    # malformed line — skip
                    continue
    except Exception:
        return None
    return None


def _compute_sha256_base(obj: Dict[str, Any], prev_hash: str) -> str:
    # canonical JSON (sorted keys, ensure_ascii=False) then append prev_hash bytes
    j = json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
    b = j + (prev_hash or "").encode("utf-8")
    return hashlib.sha256(b).hexdigest()


def append_audit(action: str, user: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Append an audit record to logs/audit/audit.jsonl.
    Returns the written audit entry (including sha256_prev and sha256_curr).
    """
    _ensure_dirs()
    last = _read_last_entry()
    prev = last.get("sha256_curr") if last and isinstance(
        last, dict) else "0" * 64
    ts = datetime.datetime.utcnow().isoformat() + "Z"

    base_entry = {
        "ts": ts,
        "user": user,
        "action": action,
        "payload": payload,
    }

    sha_curr = _compute_sha256_base(base_entry, prev)
    entry = dict(base_entry)
    entry["sha256_prev"] = prev
    entry["sha256_curr"] = sha_curr

    # append to file
    with AUDIT_FILE.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return entry


def export_audit_pack(zip_path: Optional[Path] = None) -> Path:
    """
    Create a zip file containing the audit JSONL and any prompts files.
    Returns the Path to the zip file.
    """
    _ensure_dirs()
    if zip_path is None:
        zip_path = Path("logs/audit_pack.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        if AUDIT_FILE.exists():
            z.write(AUDIT_FILE, arcname=AUDIT_FILE.name)
        # include prompts dir if present
        if PROMPTS_DIR.exists():
            for f in sorted(PROMPTS_DIR.glob("*")):
                if f.is_file():
                    z.write(f, arcname=f"prompts/{f.name}")
    return zip_path
