"""Inspect dynamic-ID dataflow in the exported ONNX graph."""
from pathlib import Path
import onnx

path = Path(__file__).resolve().parents[1] / "artifacts/models/bike_f07_o0/A3/model.onnx"
model = onnx.load(path)
nodes = list(model.graph.node)
for index, node in enumerate(nodes):
    if any("block_ids" in value or "block_tokens" in value or "selected_tokens" in value for value in [*node.input, *node.output]):
        print("ANCHOR", index, node.op_type, list(node.input), list(node.output))
        for other in nodes[max(0, index - 3):index + 8]:
            print(" ", other.op_type, list(other.input), list(other.output))
print("INPUTS", [(value.name, value.type.tensor_type.elem_type) for value in model.graph.input])
print("COUNTS", {kind: sum(node.op_type == kind for node in nodes) for kind in ("Gather", "Sort", "Cast", "Concat")})
