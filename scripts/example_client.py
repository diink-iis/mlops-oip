"""Construct an inference request from metadata, without hard-coded tensor names."""
import json
import math
import sys
import urllib.request

base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"
with urllib.request.urlopen(base + "/v2/models/mnist", timeout=10) as response:
    metadata = json.load(response)
payload = {"id": "example-1", "inputs": [{**tensor, "data": [0.0] * math.prod(tensor["shape"])}
                                        for tensor in metadata["inputs"]]}
request = urllib.request.Request(base + "/v2/models/mnist/infer", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
with urllib.request.urlopen(request, timeout=10) as response:
    print(json.dumps(json.load(response), indent=2))
