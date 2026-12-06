"""Check GHCR access without user credentials and compressed registry size."""
import argparse
import json
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

ACCEPT = ", ".join(["application/vnd.oci.image.index.v1+json", "application/vnd.oci.image.manifest.v1+json",
                    "application/vnd.docker.distribution.manifest.list.v2+json", "application/vnd.docker.distribution.manifest.v2+json"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="ghcr.io/owner/name:tag or ghcr.io/owner/name@sha256:digest")
    parser.add_argument("--output", type=Path, default=Path("reports/registry.json"))
    args = parser.parse_args()
    if not args.image.startswith("ghcr.io/"):
        parser.error("This verifier expects a GHCR image")
    image = args.image.removeprefix("ghcr.io/")
    if "@" in image:
        repository, reference = image.rsplit("@", 1)
    elif ":" in image:
        repository, reference = image.rsplit(":", 1)
    else:
        repository, reference = image, "latest"
    query = urllib.parse.urlencode({"service": "ghcr.io", "scope": f"repository:{repository}:pull"})
    try:
        with urllib.request.urlopen(f"https://ghcr.io/token?{query}", timeout=30) as response:
            token = json.load(response)["token"]

        def manifest(ref):
            request = urllib.request.Request(f"https://ghcr.io/v2/{repository}/manifests/{ref}",
                                             headers={"Authorization": f"Bearer {token}", "Accept": ACCEPT})
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response), response.headers.get("Docker-Content-Digest")

        index, digest = manifest(reference)
        if "manifests" in index:
            candidates = [entry for entry in index["manifests"]
                          if entry.get("platform", {}).get("os") == "linux"
                          and entry.get("platform", {}).get("architecture") == "amd64"]
            if len(candidates) != 1:
                raise RuntimeError("Expected exactly one linux/amd64 image")
            content, _ = manifest(candidates[0]["digest"])
        else:
            content = index
        size = sum(layer["size"] for layer in content["layers"]) + content["config"]["size"]
        report = {"image": args.image, "digest": digest, "anonymous_access": True,
                  "compressed_size_bytes": size, "limit_bytes": 1_000_000_000}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        if size >= 1_000_000_000:
            raise SystemExit("Registry image exceeds size limit")
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"Anonymous registry access failed (HTTP {exc.code}). "
                         "For a new GHCR package, set Package settings > Change visibility > Public, then rerun the workflow.") from None


if __name__ == "__main__":
    main()
