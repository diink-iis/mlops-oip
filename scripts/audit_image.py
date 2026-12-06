"""Check actual image size and installed runtime packages against the lock."""
import argparse
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def command(*args):
    return subprocess.check_output(args, text=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--output", type=Path, default=Path("reports/image-audit.json"))
    args = parser.parse_args()
    inspection = json.loads(command("docker", "image", "inspect", args.image))[0]
    code = "import importlib.metadata as m,json; print(json.dumps({d.metadata['Name'].lower().replace('_','-'):d.version for d in m.distributions()}))"
    packages = json.loads(command("docker", "run", "--rm", "--platform", "linux/amd64", "--network", "none", "--entrypoint", "python", args.image, "-c", code))
    locked = dict(re.findall(r"^([\w-]+)==([^\s]+)", (ROOT / "requirements.txt").read_text(), re.M))
    extras = sorted(set(packages) - set(locked))
    mismatches = {name: {"expected": version, "actual": packages.get(name)} for name, version in locked.items()
                  if packages.get(name) != version}
    report = {"image": args.image, "image_id": inspection["Id"], "architecture": inspection["Architecture"],
              "size_bytes": inspection["Size"], "size_limit_bytes": 1_000_000_000,
              "user": inspection["Config"]["User"], "packages": packages,
              "unexpected_packages": extras, "version_mismatches": mismatches}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["size_bytes"] >= report["size_limit_bytes"] or extras or mismatches or report["user"] != "10001:10001":
        raise SystemExit("Image audit failed")


if __name__ == "__main__":
    main()
