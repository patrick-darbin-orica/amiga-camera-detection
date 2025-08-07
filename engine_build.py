#!/usr/bin/env python3
import torch
import tensorrt as trt
import time
from pathlib import Path
from ultralytics import YOLO

# --- Configuration ---
MODEL_NAME = "yoloe-11s-seg-pf"
MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

PT_PATH = MODELS_DIR / "{}.pt".format(MODEL_NAME)
ONNX_PATH = MODELS_DIR / "{}.onnx".format(MODEL_NAME)
ENGINE_PATH = MODELS_DIR / "{}.engine".format(MODEL_NAME)

# --- Load Ultralytics model and extract underlying nn.Module ---
yolo = YOLO(str(PT_PATH))
yolo.model.to("cuda").eval()
model = yolo.model

# --- Create dummy input ---
dummy_input = torch.randn(1, 3, 640, 640, device="cuda")

# --- Export to ONNX with correct input name matching Ultralytics ---
with torch.no_grad():
    torch.onnx.export(
        model,
        dummy_input,
        str(ONNX_PATH),
        export_params=True,
        opset_version=13,
        input_names=["images"],
        output_names=["output"],
        dynamic_axes={"images": {0: "batch"}, "output": {0: "batch"}},
    )
print("ONNX export complete: {}".format(ONNX_PATH))

# --- Build TensorRT engine ---
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

print("Loading and parsing ONNX model")
builder = trt.Builder(TRT_LOGGER)
network = builder.create_network(
    1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
)
parser = trt.OnnxParser(network, TRT_LOGGER)

# Parse ONNX
onnx_bytes = ONNX_PATH.read_bytes()
if not parser.parse(onnx_bytes):
    print("Parser errors:")
    for i in range(parser.num_errors):
        print(parser.get_error(i))
    exit(1)
print("ONNX parsed successfully.")

# --- Configure builder ---
config = builder.create_builder_config()
# Use new API for workspace
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 29)  # 512MB

# Create optimization profile for dynamic "images" input
profile = builder.create_optimization_profile()
profile.set_shape("images", (1, 3, 640, 640), (1, 3, 640, 640), (1, 3, 640, 640))
config.add_optimization_profile(profile)

# Uncomment to enable FP16 precision for faster inference
# config.set_flag(trt.BuilderFlag.FP16)

print("Building TensorRT engine")
start = time.time()
# Build serialized network (or use build_engine for ICudaEngine)
engine = builder.build_engine(network, config)
end = time.time()

if engine is None:
    print("Engine build failed.")
    exit(1)

print("Built engine in {:.1f} seconds".format(end - start))

# Serialize engine to file
ENGINE_PATH.write_bytes(engine.serialize())
print("Serialized engine to {}".format(ENGINE_PATH))
