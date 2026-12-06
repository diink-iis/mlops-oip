"""Black-box contract and deterministic fuzz tests; no test-only packages needed."""
import http.client
import json
import math
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.process = None
        cls.url = os.environ.get("OIP_BASE_URL")
        if not cls.url:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            cls.url = f"http://127.0.0.1:{port}"
            cls.process = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1",
                 "--port", str(port), "--no-access-log"],
                cwd=ROOT, env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            )
            cls.addClassCleanup(cls.stop_server)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(cls.url + "/v2/health/ready", timeout=1) as response:
                    if response.status == 200:
                        break
            except (OSError, urllib.error.URLError):
                time.sleep(0.1)
        else:
            raise RuntimeError("Server did not become ready")
        with urllib.request.urlopen(cls.url + "/v2/models/mnist") as response:
            cls.metadata = json.load(response)

    @classmethod
    def stop_server(cls):
        if cls.process:
            cls.process.terminate()
            try:
                cls.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                cls.process.kill()
                cls.process.wait()

    def request(self, path, body=None, raw=None, method=None, content_type="application/json"):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        request = urllib.request.Request(self.url + path, data=data, method=method,
                                         headers={"Content-Type": content_type})
        try:
            response = urllib.request.urlopen(request, timeout=15)
        except urllib.error.HTTPError as exc:
            response = exc
        with response:
            self.assertIn("application/json", response.headers.get("Content-Type", ""))
            return response.status, json.load(response)

    def payload(self, data=None):
        tensor = self.metadata["inputs"][0]
        count = math.prod(tensor["shape"])
        return {"id": "тест-42", "inputs": [{**tensor, "data": [0.0] * count if data is None else data}]}

    def assert_prediction(self, response):
        self.assertEqual(response["model_name"], self.metadata["name"])
        self.assertEqual(response["model_version"], self.metadata["versions"][0])
        self.assertEqual(len(response["outputs"]), len(self.metadata["outputs"]))
        for actual, expected in zip(response["outputs"], self.metadata["outputs"]):
            for key in ("name", "shape", "datatype"):
                self.assertEqual(actual[key], expected[key])
            self.assertEqual(len(actual["data"]), math.prod(expected["shape"]))
            self.assertTrue(all(type(x) in (float, int) and math.isfinite(x) for x in actual["data"]))

    def test_metadata_and_health(self):
        for path in ("/v2", "/v2/", "/v2/health/live", "/v2/health/ready",
                     "/v2/models/mnist/ready", "/v2/models/mnist/versions/1/ready"):
            with self.subTest(path=path):
                status, body = self.request(path)
                self.assertEqual(status, 200)
        _, server = self.request("/v2")
        self.assertEqual(server["extensions"], [])
        status, versioned = self.request("/v2/models/mnist/versions/1")
        self.assertEqual(status, 200)
        self.assertEqual(versioned, self.metadata)
        self.assertEqual(self.metadata["inputs"][0]["shape"], [1, 1, 28, 28])

    def test_inference_and_version(self):
        for path in ("/v2/models/mnist/infer", "/v2/models/mnist/versions/1/infer"):
            status, response = self.request(path, self.payload())
            self.assertEqual(status, 200)
            self.assertEqual(response["id"], "тест-42")
            self.assert_prediction(response)

    def test_natural_shape_and_flat_data_agree(self):
        data = [random.Random(index).random() for index in range(784)]
        nested = [[ [data[index:index + 28] for index in range(0, 784, 28)] ]]
        status_flat, flat = self.request("/v2/models/mnist/infer", self.payload(data))
        status_nested, natural = self.request("/v2/models/mnist/infer", self.payload(nested))
        self.assertEqual((status_flat, status_nested), (200, 200))
        self.assertEqual(flat, natural)

    def test_outputs_id_and_parameters(self):
        body = self.payload()
        body["parameters"] = {"trace": "demo", "n": 2, "flag": True}
        body["inputs"][0]["parameters"] = {}
        body["outputs"] = [{"name": self.metadata["outputs"][0]["name"], "parameters": {}}]
        body["id"] = ""
        status, response = self.request("/v2/models/mnist/infer", body)
        self.assertEqual(status, 200)
        self.assertEqual(response["id"], "")
        del body["id"]
        body["outputs"] = []
        status, response = self.request("/v2/models/mnist/infer", body)
        self.assertEqual(status, 200)
        self.assertNotIn("id", response)
        self.assertEqual(response["outputs"], [])

    def test_predictions_depend_on_input(self):
        _, zeros = self.request("/v2/models/mnist/infer", self.payload())
        _, ones = self.request("/v2/models/mnist/infer", self.payload([1.0] * 784))
        self.assertNotEqual(zeros["outputs"][0]["data"], ones["outputs"][0]["data"])

    def test_escaped_unicode_request_id(self):
        payload = self.payload()
        payload["id"] = "\ud800"
        status, response = self.request("/v2/models/mnist/infer", payload)
        self.assertEqual(status, 200)
        self.assertEqual(response["id"], payload["id"])

    def test_fuzz_valid_using_metadata_only(self):
        rng = random.Random(20261201)
        count = math.prod(self.metadata["inputs"][0]["shape"])
        samples = [[value] * count for value in (0, 1, -1, 3.4028234663852886e38,
                                                  -3.4028234663852886e38, 1e-45)]
        samples.extend([[rng.uniform(-1000, 1000) for _ in range(count)] for _ in range(50)])
        samples.extend([[rng.random() for _ in range(count)] for _ in range(20)])
        for index, data in enumerate(samples):
            with self.subTest(case=index):
                status, response = self.request("/v2/models/mnist/infer", self.payload(data))
                self.assertEqual(status, 200)
                self.assert_prediction(response)

    def test_invalid_requests(self):
        invalid = [[], 42, "string", {}, {"inputs": []}, {"inputs": [None]}]
        for key, values in {
            "shape": [None, [], [1, 1, 28, 27], [2, 1, 28, 28], [-1, 1, 28, 28],
                      [True, 1, 28, 28], [1.0, 1, 28, 28], [2 ** 64, 1, 28, 28]],
            "name": [None, "wrong"], "datatype": [None, "FP64", "INT32"],
            "data": [None, [], [0] * 783, [0] * 785, [[0] * 784],
                     [True] * 784, ["0"] * 784, [None] * 784,
                     [1e39] * 784, [float("inf")] * 784, [float("nan")] * 784],
            "parameters": [None, [], {"bad": []}],
        }.items():
            for value in values:
                body = self.payload()
                body["inputs"][0][key] = value
                invalid.append(body)
        for key, values in {"id": [1, None], "outputs": [None, {}, [None], [{"name": "wrong"}]],
                            "parameters": [None, {"bad": {}}]}.items():
            for value in values:
                body = self.payload()
                body[key] = value
                invalid.append(body)
        duplicated = self.payload()
        duplicated["inputs"] *= 2
        invalid.append(duplicated)
        for index, body in enumerate(invalid):
            with self.subTest(case=index):
                status, response = self.request("/v2/models/mnist/infer", body)
                self.assertEqual(status, 400)
                self.assertEqual(set(response), {"error"})
                self.assertIsInstance(response["error"], str)

    def test_malformed_and_oversized_body(self):
        for raw in (b"", b"{", b"\xff", b"[" * 2000, b"null", b'{"x": 1e9999}'):
            status, response = self.request("/v2/models/mnist/infer", raw=raw, method="POST")
            self.assertEqual(status, 400)
            self.assertIn("error", response)
        status, _ = self.request("/v2/models/mnist/infer", raw=b" " * (128 * 1024 + 1))
        self.assertEqual(status, 413)
        status, _ = self.request("/v2/models/mnist/infer", self.payload(), content_type="text/plain")
        self.assertEqual(status, 415)

    def test_chunked_request_size_limit(self):
        from urllib.parse import urlsplit
        url = urlsplit(self.url)
        connection = http.client.HTTPConnection(url.hostname, url.port, timeout=10)
        try:
            connection.request("POST", "/v2/models/mnist/infer", iter([b" " * 65536] * 3),
                               headers={"Content-Type": "application/json"}, encode_chunked=True)
            response = connection.getresponse()
            self.assertEqual(response.status, 413)
            self.assertIn("error", json.loads(response.read()))
        finally:
            connection.close()

    def test_unknown_routes_models_versions_methods(self):
        for path in ("/v2/models/unknown", "/v2/models/unknown/ready",
                     "/v2/models/mnist/versions/2", "/v2/models/mnist/versions/2/ready", "/missing"):
            status, body = self.request(path)
            self.assertEqual(status, 404)
            self.assertIn("error", body)
        status, body = self.request("/v2/models/unknown/infer", self.payload())
        self.assertEqual(status, 404)
        self.assertIn("error", body)
        status, body = self.request("/v2/models/mnist/infer")
        self.assertEqual(status, 405)
        self.assertIn("error", body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
