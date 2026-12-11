"""Export the Qwen4 checkpoint as a stateful OpenVINO INT4 model."""

import argparse
import gc
import json
import mmap
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import torch
from openvino import Core, Type, save_model
from optimum.commands.optimum_cli import main as optimum_cli
from optimum.exporters.openvino import model_patcher
from transformers.core_model_loading import Concatenate


class MappedShard:
    """Read a safetensors shard without Windows copy-on-write commit charges."""

    DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "I64": torch.int64}

    def __init__(self, path):
        with Path(path).open("rb") as file:
            self.mapping = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        header_size = struct.unpack_from("<Q", self.mapping)[0]
        self.data_start = 8 + header_size
        self.header = json.loads(self.mapping[8:self.data_start])
        self.metadata_value = self.header.pop("__metadata__", None)

    def keys(self):
        return self.header.keys()

    def metadata(self):
        return self.metadata_value

    def get_slice(self, key):
        return MappedSlice(self, self.header[key])

    def get_tensor(self, key):
        return self.get_slice(key)[...]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        # Torch retains the backing buffer while any loaded tensor uses it.
        self.mapping = None


class MappedSlice:
    def __init__(self, shard, entry):
        self.shard = shard
        self.entry = entry

    def get_shape(self):
        return self.entry["shape"]

    def get_dtype(self):
        return self.entry["dtype"]

    def __getitem__(self, index):
        shape = self.get_shape()
        dtype = self.shard.DTYPES[self.get_dtype()]
        start, end = self.entry["data_offsets"]
        size = torch.Size(shape).numel()
        offset = self.shard.data_start + start
        if start < 0 or end - start != size * dtype.itemsize or self.shard.data_start + end > len(self.shard.mapping):
            raise ValueError("Invalid safetensors tensor offsets")
        if not size:
            return torch.empty(shape, dtype=dtype)[index]
        return torch.frombuffer(self.shard.mapping, dtype=dtype, count=size, offset=offset).reshape(shape)[index]


def read_checkpoint_from_disk(source):
    from transformers import modeling_utils

    original = modeling_utils.safe_open

    def open_shard(path, *, framework, device="cpu", **kwargs):
        if Path(path).resolve().parent == source and framework == "pt" and str(device) == "cpu":
            return MappedShard(path)
        return original(path, framework=framework, device=device, **kwargs)

    modeling_utils.safe_open = open_shard


def stage_large_weights(directory):
    """Keep the n-gram table and fused experts file-backed during tracing."""
    original_concat = Concatenate.convert

    def mapped_tensor(shape, dtype):
        elements = torch.Size(shape).numel()
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as backing:
            backing.truncate(elements * dtype.itemsize)
        return torch.from_file(backing.name, shared=True, size=elements, dtype=dtype).reshape(shape)

    @torch.no_grad()
    def concatenate(operation, input_dict, source_patterns, target_patterns, **kwargs):
        if operation.num_shards_attribute != "split_ngram_parts":
            return original_concat(operation, input_dict, source_patterns, target_patterns, **kwargs)
        parts = [tensor for name in source_patterns for tensor in input_dict.pop(name, [])]
        shape = list(parts[0].shape)
        shape[operation.dim] = sum(part.shape[operation.dim] for part in parts)
        table = mapped_tensor(shape, parts[0].dtype)
        offset = 0
        for part in parts:
            length = part.shape[operation.dim]
            table.narrow(operation.dim, offset, length).copy_(part)
            offset += length
        return {operation.get_target_pattern(target_patterns): table}

    @torch.no_grad()
    def prepare_experts(experts):
        rebuild_hook = getattr(experts, "_ov_gate_up_proj_hook", None)
        if rebuild_hook is not None:
            rebuild_hook.remove()
            del experts._ov_gate_up_proj_hook
        else:
            weight = experts.gate_up_proj
            for name, half in zip(("ov_gate_proj", "ov_up_proj"), weight.detach().chunk(2, dim=-2)):
                staged = mapped_tensor(half.shape, half.dtype)
                staged.copy_(half)
                setattr(experts, name, torch.nn.Parameter(staged, requires_grad=False))
            experts._ov_gate_up_proj_requires_grad = weight.requires_grad
            del experts.gate_up_proj
        experts._openvino_module_extension_patch_orig_forward = experts.forward

    Concatenate.convert = concatenate
    model_patcher._prepare_qwen4_exp_moe_weights = prepare_experts


def verify_int4(directory):
    model_path = directory / "openvino_language_model.xml"
    model = Core().read_model(model_path)
    if not any(
        node.get_type_name() == "Constant" and node.get_element_type() in (Type.i4, Type.u4)
        for node in model.get_ops()
    ):
        raise RuntimeError(f"No INT4 weights found in {model_path}")


def export_packed_text(source, staging, vision):
    from optimum.exporters.openvino.__main__ import main_export
    from optimum.exporters.openvino.model_configs import Qwen4MoeOpenVINOConfig
    from optimum.intel.openvino.configuration import OVConfig, OVWeightQuantizationConfig
    from optimum.intel.openvino.quantization import _int8_embedding_table_quantization, _weight_only_quantization

    parts = ("language", "text_embeddings", "ngram_embeddings")
    Qwen4MoeOpenVINOConfig.SUPPORTED_BEHAVIORS = list(parts)
    quantization = OVWeightQuantizationConfig(bits=4, sym=False, ratio=1.0, group_size=128, all_layers=True)
    raw = staging / "uncompressed"
    if not (raw / "export-complete").is_file():
        main_export(
            str(source), raw, task="image-text-to-text", local_files_only=True,
            convert_tokenizer=True, ov_config=OVConfig(quantization_config=quantization),
        )
        (raw / "export-complete").touch()

    core = Core()
    for part in parts:
        filename = f"openvino_{part}_model.xml"
        if (staging / filename).is_file() and (staging / filename).with_suffix(".bin").is_file():
            continue
        print(f"Compressing {part}", flush=True)
        model = core.read_model(raw / filename)
        if part == "language":
            _weight_only_quantization(model, quantization)
        else:
            _int8_embedding_table_quantization(model)
        temp = staging / f"{part}.partial.xml"
        save_model(model, temp, compress_to_fp16=False)
        del model
        temp.with_suffix(".bin").replace((staging / filename).with_suffix(".bin"))
        temp.replace(staging / filename)
        gc.collect()

    for name in ("config.json", "generation_config.json", "chat_template.jinja",
                 "openvino_tokenizer.xml", "openvino_tokenizer.bin",
                 "openvino_detokenizer.xml", "openvino_detokenizer.bin"):
        origin = source if name == "chat_template.jinja" else raw
        shutil.copyfile(origin / name, staging / name)
    for part in ("vision_embeddings", "vision_embeddings_merger", "vision_embeddings_pos"):
        for extension in ("xml", "bin"):
            name = f"openvino_{part}_model.{extension}"
            shutil.copyfile(vision / name, staging / name)
    for name in ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json"):
        shutil.copyfile(vision / name, staging / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("models/qwen4-source"))
    parser.add_argument("--output", type=Path, default=Path("models/Qwen4-35B-A3B-INT4-OV"))
    parser.add_argument("--vision-ir", type=Path, help="Use these vision components with a restored text checkpoint")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    if not (args.source / "config.json").is_file():
        parser.error(f"Expected a local Hugging Face checkpoint at {args.source}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    read_checkpoint_from_disk(args.source.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staging = args.output.with_name(args.output.name + ".partial")
    if staging.exists() and args.vision_ir is None:
        parser.error(f"Move the previous partial export aside: {staging}")
    scratch = Path(tempfile.mkdtemp(prefix=".qwen4-weights-", dir=staging.parent)).resolve()
    stage_large_weights(scratch)

    try:
        if args.vision_ir is not None:
            export_packed_text(args.source, staging, args.vision_ir)
        else:
            # Use the exporter's per-component quantization, including INT8 for the PLE table.
            sys.argv = [
                "optimum-cli", "export", "openvino", "--model", str(args.source),
                "--task", "image-text-to-text", "--weight-format", "int4",
                "--ratio", "1.0", "--group-size", "128", str(staging),
            ]
            optimum_cli()
        verify_int4(staging)
        if args.vision_ir is not None:
            raw = staging / "uncompressed"
            if raw.resolve().parent != staging.resolve():
                raise RuntimeError(f"Unexpected uncompressed output location: {raw}")
            shutil.rmtree(raw)
        staging.rename(args.output)
        print(f"OpenVINO INT4 IR saved to {args.output.resolve()}")
    finally:
        gc.collect()
        if scratch.parent == staging.parent.resolve():
            try:
                shutil.rmtree(scratch)
            except PermissionError:
                # PyTorch can retain Windows file mappings until process exit.
                print(f"Temporary weight buffers can be removed after exit: {scratch}")


if __name__ == "__main__":
    main()
