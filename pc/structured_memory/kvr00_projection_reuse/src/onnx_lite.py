"""Minimal read-only ONNX protobuf reader for graph audit; no third-party ONNX package."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def _varint(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if offset >= len(data) or shift > 63:
            raise ValueError("Invalid protobuf varint")
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, offset
        shift += 7


def fields(data: bytes):
    offset = 0
    while offset < len(data):
        key, offset = _varint(data, offset)
        number, wire = key >> 3, key & 7
        if wire == 0:
            value, offset = _varint(data, offset)
        elif wire == 1:
            value = data[offset:offset + 8]
            offset += 8
        elif wire == 2:
            size, offset = _varint(data, offset)
            value = data[offset:offset + size]
            if len(value) != size:
                raise ValueError("Truncated protobuf field")
            offset += size
        elif wire == 5:
            value = data[offset:offset + 4]
            offset += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire}")
        yield number, wire, value


def _one(data: bytes, number: int, default=None):
    values = [value for field, _, value in fields(data) if field == number]
    if len(values) > 1:
        raise ValueError(f"Repeated singular protobuf field {number}")
    return values[0] if values else default


def _text(value: bytes) -> str:
    return value.decode("utf-8")


def parse_tensor(data: bytes) -> dict:
    dims = []
    for number, wire, value in fields(data):
        if number == 1 and wire == 0:
            dims.append(value)
        elif number == 1 and wire == 2:
            offset = 0
            while offset < len(value):
                item, offset = _varint(value, offset)
                dims.append(item)
    name = _text(_one(data, 8, b""))
    dtype = _one(data, 2, 0)
    raw = _one(data, 9, b"")
    return {"name": name, "dims": dims, "data_type": dtype, "raw_data": raw}


def parse_node(data: bytes) -> dict:
    constants = []
    for number, _, value in fields(data):
        if number != 5:
            continue
        tensor_data = _one(value, 5)
        if tensor_data is not None:
            constants.append({"name": _text(_one(value, 1, b"")), "tensor": parse_tensor(tensor_data)})
    return {
        "inputs": [_text(value) for number, _, value in fields(data) if number == 1],
        "outputs": [_text(value) for number, _, value in fields(data) if number == 2],
        "name": _text(_one(data, 3, b"")),
        "op_type": _text(_one(data, 4, b"")),
        "constants": constants,
    }


def load_graph(path: Path) -> dict:
    model_data = path.read_bytes()
    graph_data = _one(model_data, 7)
    if graph_data is None:
        raise ValueError("ONNX ModelProto.graph is missing")
    initializers = {}
    nodes = []
    for number, _, value in fields(graph_data):
        if number == 1:
            nodes.append(parse_node(value))
        elif number == 5:
            tensor = parse_tensor(value)
            initializers[tensor["name"]] = tensor
    return {
        "path": path,
        "model_sha256": hashlib.sha256(model_data).hexdigest(),
        "initializers": initializers,
        "nodes": nodes,
    }


def tensor_array(tensor: dict) -> np.ndarray:
    if tensor["data_type"] != 1:
        raise ValueError(f"Only FLOAT initializers are supported: {tensor['name']}")
    array = np.frombuffer(tensor["raw_data"], dtype="<f4")
    if int(np.prod(tensor["dims"], dtype=np.int64)) != array.size:
        raise ValueError(f"Tensor raw byte size differs from shape: {tensor['name']}")
    return array.reshape(tensor["dims"])


def consumers(graph: dict, initializer_name: str) -> list[dict]:
    return [
        {"name": node["name"], "op_type": node["op_type"], "outputs": node["outputs"]}
        for node in graph["nodes"] if initializer_name in node["inputs"]
    ]
