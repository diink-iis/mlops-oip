"""Fail if an SPDX SBOM contains Python packages outside the runtime lock."""
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote

root = Path(__file__).resolve().parents[1]
locked = dict(re.findall(r"^([\w-]+)==([^\s]+)", (root / "requirements.txt").read_text(), re.M))
sbom = json.loads(Path(sys.argv[1]).read_text())
found = set()
unexpected = set()
for package in sbom["packages"]:
    for ref in package.get("externalRefs", []):
        purl = ref.get("referenceLocator", "")
        if not purl.startswith("pkg:pypi/"):
            continue
        name, version = unquote(purl.removeprefix("pkg:pypi/").split("?", 1)[0]).rsplit("@", 1)
        name = re.sub(r"[-_.]+", "-", name).lower()
        found.add(name)
        if locked.get(name) != version:
            unexpected.add(f"{name}=={version}")
missing = set(locked) - found
report = {"python_packages": len(found), "unexpected": sorted(unexpected), "missing": sorted(missing)}
print(json.dumps(report, indent=2))
if unexpected or missing:
    raise SystemExit("SBOM does not match the runtime dependency lock")
