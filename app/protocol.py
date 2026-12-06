"""Validation for the JSON portion of Open Inference Protocol v2."""
import math

import numpy as np

FP32_MAX = float(np.finfo(np.float32).max)


class ProtocolError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def require(condition, message):
    if not condition:
        raise ProtocolError(message)


def parameters(obj):
    if "parameters" not in obj:
        return
    values = obj["parameters"]
    require(isinstance(values, dict), "parameters must be an object")
    for value in values.values():
        require(type(value) in (str, bool, int, float), "parameter values must be scalars")
        if type(value) is float:
            require(math.isfinite(value), "parameter numbers must be finite")


def flatten_data(data, shape):
    require(isinstance(data, list), "data must be an array")
    count = math.prod(shape)
    # OIP allows both row-major flat arrays and the natural tensor shape.
    if len(data) == count and all(not isinstance(value, list) for value in data):
        flat = data
    else:
        flat = []

        def walk(node, dimensions):
            if not dimensions:
                require(not isinstance(node, list), "data nesting does not match shape")
                flat.append(node)
                return
            require(isinstance(node, list) and len(node) == dimensions[0],
                    "data dimensions do not match shape")
            for child in node:
                walk(child, dimensions[1:])

        walk(data, shape)
    for value in flat:
        require(type(value) in (int, float), "FP32 data must contain numbers, not strings or booleans")
        # Compare before converting large Python integers to floats.
        require(-FP32_MAX <= value <= FP32_MAX, "data must contain finite FP32 values")
    return np.asarray(flat, dtype=np.float32).reshape(shape)


def validate_request(body, model):
    require(isinstance(body, dict), "request must be an object")
    if "id" in body:
        require(isinstance(body["id"], str), "id must be a string")
    parameters(body)
    inputs = body.get("inputs")
    require(isinstance(inputs, list) and len(inputs) == 1, "exactly one input is required")
    tensor = inputs[0]
    require(isinstance(tensor, dict), "input must be an object")
    require(tensor.get("name") == model.input["name"], "unknown input name; consult model metadata")
    require(tensor.get("datatype") == model.input["datatype"], "input datatype must be FP32")
    shape = tensor.get("shape")
    require(isinstance(shape, list) and all(type(value) is int for value in shape),
            "shape must be an array of integers")
    require(shape == model.input["shape"], "input shape must match model metadata")
    parameters(tensor)
    values = flatten_data(tensor.get("data"), shape)
    requested = body.get("outputs", [{"name": model.output["name"]}])
    require(isinstance(requested, list), "outputs must be an array")
    require(len(requested) <= 1, "duplicate or excessive outputs")
    for output in requested:
        require(isinstance(output, dict), "requested output must be an object")
        require(output.get("name") == model.output["name"], "unknown output name; consult model metadata")
        parameters(output)
    return values, bool(requested)
