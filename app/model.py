"""Small CPU model using the evaluator shipped with the permitted onnx package."""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = "mnist"
MODEL_VERSION = "1"


def tensor_metadata(value):
    tensor = value.type.tensor_type
    if tensor.elem_type != onnx.TensorProto.FLOAT:
        raise RuntimeError("The pinned model must use FP32 tensors")
    shape = [dimension.dim_value for dimension in tensor.shape.dim]
    if not shape or any(dimension <= 0 for dimension in shape):
        raise RuntimeError("The pinned model must have static positive dimensions")
    return {"name": value.name, "datatype": "FP32", "shape": shape}


class Model:
    def __init__(self):
        lock = json.loads((ROOT / "model.lock.json").read_text())
        payload = (ROOT / "models" / lock["filename"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != lock["sha256"]:
            raise RuntimeError("Model integrity check failed")
        graph = onnx.load_model_from_string(payload)
        onnx.checker.check_model(graph)
        self.input = tensor_metadata(graph.graph.input[0])
        self.output = tensor_metadata(graph.graph.output[0])
        if len(graph.graph.input) != 1 or len(graph.graph.output) != 1:
            raise RuntimeError("Expected one input and one output")
        if self.input["shape"] != [1, 1, 28, 28] or self.output["shape"] != [1, 10]:
            raise RuntimeError("Unexpected model signature")
        self.evaluator = ReferenceEvaluator(graph)
        # Startup must complete a real prediction before reporting readiness.
        self.predict(np.zeros(self.input["shape"], dtype=np.float32))

    def metadata(self):
        return {
            "name": MODEL_NAME,
            "versions": [MODEL_VERSION],
            "platform": "onnx_onnxv1",
            "inputs": [self.input],
            "outputs": [self.output],
        }

    def predict(self, values):
        # Valid images already lie in [0, 1]. Clipping makes all finite FP32
        # values safe for the graph, including metadata-driven fuzz inputs.
        values = np.clip(values, 0.0, 1.0)
        result = self.evaluator.run(None, {self.input["name"]: values})[0]
        if list(result.shape) != self.output["shape"] or not np.isfinite(result).all():
            raise RuntimeError("Unexpected model output")
        return result.astype(np.float32, copy=False).ravel().tolist()
