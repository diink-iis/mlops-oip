"""Fetch only the pinned ONNX artifact. No Hugging Face SDK or remote code."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def main():
    lock = json.loads((ROOT / "model.lock.json").read_text())
    target = ROOT / "models" / lock["filename"]
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == lock["sha256"]:
        print(f"Verified {target.name}")
        return
    url = (f"https://huggingface.co/{lock['repository']}/resolve/"
           f"{lock['revision']}/{lock['filename']}")
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read(lock["size_bytes"] + 1)
    if len(payload) != lock["size_bytes"] or hashlib.sha256(payload).hexdigest() != lock["sha256"]:
        raise RuntimeError("Model size or SHA256 mismatch")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_bytes(payload)
    temporary.replace(target)
    print(f"Downloaded and verified {target.name}: {len(payload)} bytes")


if __name__ == "__main__":
    main()
