"""Recover a Hugging Face text checkpoint from the LookAtMyQuant Qwen4 14.0 GB pack."""

import argparse
import json
import math
import shutil
import sys
from functools import lru_cache
from pathlib import Path

import ml_dtypes
import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads
from safetensors import safe_open
from safetensors.numpy import load_file, save_file


TEXT_PREFIX = "model.language_model."
BF16 = ml_dtypes.bfloat16


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def bit_layout(codec, fmt, width):
    if codec.is_rtr_fmt(fmt):
        offsets = codec.rtr_bit_offsets(width, codec.PERIODIC_RTR_KSEQ[fmt])
        return offsets, 4095
    bits = int(fmt[2:])
    return np.arange(width, dtype=np.int64) * bits, (1 << bits) - 1


@njit(parallel=True)
def decode_rotated(words, scales, lut, signs, offsets, mask, norm):
    """Decode each row, then undo the signed Hadamard transform in place."""
    rows, words_per_row = words.shape
    width = offsets.size
    weights = np.empty((rows, width), dtype=np.float32)
    for row in prange(rows):
        for column in range(width):
            offset = offsets[column]
            word = offset >> 5
            shift = offset & 31
            value = np.uint64(words[row, word]) >> shift
            if word + 1 < words_per_row:
                value |= np.uint64(words[row, word + 1]) << (32 - shift)
            weights[row, column] = lut[value & mask] * scales[row]
        half = 1
        while half < width:
            for start in range(0, width, 2 * half):
                for column in range(start, start + half):
                    a = weights[row, column]
                    b = weights[row, column + half]
                    weights[row, column] = a + b
                    weights[row, column + half] = a - b
            half *= 2
        for column in range(width):
            weights[row, column] = weights[row, column] * norm * signs[column]
    return weights


def decode_rows(codec, fmt, codes, scales, lut, signs, width):
    offsets, mask = bit_layout(codec, fmt, width)
    words = np.ascontiguousarray(codes).view("<u4")
    if width & (width - 1) or offsets.max() // 32 >= words.shape[-1]:
        raise ValueError(f"Invalid layout for {fmt} with {width} columns")
    return decode_rotated(words, scales.astype(np.float32), lut.astype(np.float32).ravel(),
                          signs, offsets, np.uint64(mask), np.float32(1 / math.sqrt(width)))


def matrix(codec, packed, prefix, fmt, shape, luts):
    if fmt == "fp16":
        return packed.get_tensor(prefix + "dense")
    rows, width = shape
    keys = packed.keys()
    signs = packed.get_tensor(prefix + "s_in")
    lut_key = prefix + "lut"
    lut = packed.get_tensor(lut_key) if lut_key in keys else luts[fmt]
    codes = packed.get_slice(prefix + "codes")
    scales = packed.get_slice(prefix + "scales")
    # A few matrices also rotate their output. Keep those in float32 until both rotations are undone.
    rotated_output = prefix + "s_out" in keys
    weights = np.empty(shape, dtype=np.float32 if rotated_output else BF16)
    for start in range(0, rows, 1024):
        end = min(start + 1024, rows)
        weights[start:end] = decode_rows(codec, fmt, codes[start:end], scales[start:end], lut, signs, width)
    if rotated_output:
        weights = (codec.fwht_pow2_np(weights.T) * packed.get_tensor(prefix + "s_out")).T
    return np.ascontiguousarray(weights, dtype=BF16)


def experts(codec, packed, meta, side, luts):
    count = meta["num_experts"]
    hidden, intermediate = meta["hidden_size"], meta["intermediate_size"]
    rows, width = (2 * intermediate, hidden) if side == "gu" else (hidden, intermediate)
    weights = np.empty((count, rows, width), dtype=BF16)
    seen = np.zeros(count, dtype=bool)
    keys = packed.keys()
    for fmt, info in meta[f"{side}_formats"].items():
        prefix = f"exp.{side}.{fmt}."
        ids = packed.get_tensor(prefix + "eids")
        codes = packed.get_slice(prefix + "codes")
        scales = packed.get_slice(prefix + "scales")
        lut_key = info.get("lut_key", prefix + "lut")
        lut = packed.get_tensor(lut_key) if lut_key in keys else luts.get(lut_key, luts[fmt])
        signs = (packed.get_tensor("exp.gu.s_in") if side == "gu" else
                 codec.unpack_signs_np(packed.get_tensor(prefix + "s_in_bits"), width))
        output_signs = (codec.unpack_signs_np(packed.get_tensor(prefix + "s_out_bits"), rows)
                        if info["out_rot"] else None)
        for slot, expert_id in enumerate(ids):
            if not 0 <= expert_id < count or seen[expert_id]:
                raise ValueError(f"Invalid or repeated {side} expert {expert_id}")
            weight = decode_rows(codec, fmt, codes[slot], scales[slot], lut,
                                 signs if side == "gu" else signs[slot], width)
            if output_signs is not None:
                weight = (codec.fwht_pow2_np(weight.T) * output_signs[slot]).T
            weights[expert_id] = weight
            seen[expert_id] = True
    if not seen.all():
        raise ValueError(f"Missing {side} experts")
    return weights


def vocab_matrix(codec, source, name, luts):
    meta = load_json(source / f"{name}_meta.json")
    count, width = meta["shape"]
    weights = np.empty((count, width), dtype=BF16)
    seen = np.zeros(count, dtype=bool)
    with safe_open(source / f"{name}_packed.safetensors", framework="np") as packed:
        keys = packed.keys()
        for bucket in meta["buckets"]:
            prefix = f"b{bucket['bucket']}."
            fmt = bucket["fmt"]
            ids = packed.get_tensor(prefix + "rows")
            if (np.any((ids < 0) | (ids >= count)) or seen[ids].any()
                    or len(np.unique(ids)) != len(ids)):
                raise ValueError(f"Invalid or repeated {name} rows")
            seen[ids] = True
            if fmt == "fp16":
                weights[ids] = packed.get_tensor(prefix + "dense")
                continue
            signs = packed.get_tensor(prefix + "s_in")
            lut_key = prefix + "lut"
            lut = packed.get_tensor(lut_key) if lut_key in keys else luts[fmt]
            codes = packed.get_slice(prefix + "codes")
            scales = packed.get_slice(prefix + "scales")
            for start in range(0, len(ids), 1024):
                end = min(start + 1024, len(ids))
                weights[ids[start:end]] = decode_rows(
                    codec, fmt, codes[start:end], scales[start:end], lut, signs, width
                )
    if not seen.all():
        raise ValueError(f"Missing {name} rows")
    return weights


def ngram_shards(codec, source, count, luts, pending):
    meta = load_json(source / "ple_ngram_meta.json")
    rows, width, block = meta["num_rows"], meta["dim"], meta["block_rows"]
    shard_rows, remainder = divmod(rows, count)
    if remainder or meta["version"] != "v2-100m-two-budget":
        raise ValueError("Unexpected n-gram table layout")
    index = source / "ple_ngram_index.bin"
    ids = np.memmap(index, mode="r", dtype=np.uint8, shape=(rows,))
    prefix = np.memmap(index, mode="r", dtype="<u4", offset=rows,
                       shape=((rows + block - 1) // block, len(meta["buckets"])))
    table = np.memmap(source / "ple_ngram.bin", mode="r", dtype=np.uint8)
    signs = load_file(source / "ple_ngram_meta.safetensors")
    if len(table) != meta["bin_bytes"] or ids.max() >= len(meta["buckets"]):
        raise ValueError("Invalid packed n-gram table")
    for shard in pending:
        start = shard * shard_rows
        weights = np.empty((shard_rows, width), dtype=BF16)
        for local in range(0, shard_rows, 16384):
            position = start + local
            batch_ids = ids[position:min(position + 16384, start + shard_rows)]
            block_id = position // block
            prior_ids = ids[block_id * block:position]
            for bucket_id, bucket in enumerate(meta["buckets"]):
                selected = np.flatnonzero(batch_ids == bucket_id)
                if selected.size == 0:
                    continue
                first = int(prefix[block_id, bucket_id]) + np.count_nonzero(prior_ids == bucket_id)
                row_bytes = bucket["row_bytes"]
                offset = bucket["byte_offset"] + first * row_bytes
                raw = table[offset:offset + selected.size * row_bytes].reshape(-1, row_bytes)
                codes = np.ascontiguousarray(raw[:, :-2])
                fmt = bucket["fmt"]
                if codec.is_rtr_fmt(fmt):
                    codes = codes.view("<i4")
                scales = np.ascontiguousarray(raw[:, -2:]).view("<f2").ravel()
                weights[local + selected] = decode_rows(
                    codec, fmt, codes, scales, luts[fmt], signs[f"b{bucket_id}.s_in"], width
                )
        yield shard, weights


def unpack(source, output, vision_ir, reference_index, codec):
    manifest = load_json(source / "manifest.json")
    if manifest["format"] != "qwen4-packed-1" or manifest["tier"] != "lamq_v4_14p0gb_v060":
        raise ValueError("Expected the Qwen4-35B-A3B-LookAtMyQuant-14.0GB checkpoint")
    config = load_json(source / "config.json")
    text = config["text_config"]
    text["mtp_num_hidden_layers"] = 0
    text.pop("mtp", None)
    luts = load_file(source / "luts.safetensors")
    steering = load_file(source / "steering.safetensors")
    if any(key.startswith(("lora.", "stage4_row_scale.")) for key in steering):
        raise ValueError("Unexpected adapters in the 14.0 GB checkpoint")

    # Keep completed shards on interruption. The index publishes the checkpoint after all shards exist.
    output.mkdir(parents=True, exist_ok=True)
    inventory = {}

    def reuse(name):
        path = output / name
        if not path.is_file():
            return False
        with safe_open(path, framework="np") as saved:
            inventory.update(dict.fromkeys(saved.keys(), name))
        return True

    def write(name, tensors):
        temp = output / (name + ".partial")
        save_file(tensors, temp, metadata={"format": "pt"})
        temp.replace(output / name)
        inventory.update(dict.fromkeys(tensors, name))

    for tensor_name, pack in ((TEXT_PREFIX + "embed_tokens.weight", "embed"), ("lm_head.weight", "head")):
        name = f"{pack}.safetensors"
        if not reuse(name):
            write(name, {tensor_name: vocab_matrix(codec, source, pack, luts)})
            print(f"Restored {pack}", flush=True)
    write("mixer.safetensors", {
        key: value for key, value in steering.items() if key.startswith(TEXT_PREFIX + "hyper_connection_mixer.")
    })
    for layer in range(text["num_hidden_layers"]):
        name = f"layer-{layer:02d}.safetensors"
        if reuse(name):
            continue
        prefix = f"{TEXT_PREFIX}layers.{layer}."
        path = source / f"layer_{layer:02d}_packed.safetensors"
        meta = load_json(source / f"layer_{layer:02d}_meta.json")
        weights = {key: value for key, value in steering.items() if key.startswith(prefix)}
        with safe_open(path, framework="np") as packed:
            for linear, info in meta["linears"].items():
                weights[prefix + linear + ".weight"] = matrix(
                    codec, packed, f"lin.{linear}.", info["fmt"], info["shape"], luts
                )
            weights[prefix + "mlp.experts.gate_up_proj"] = experts(codec, packed, meta["experts"], "gu", luts)
            weights[prefix + "mlp.experts.down_proj"] = experts(codec, packed, meta["experts"], "dn", luts)
        write(name, weights)
        print(f"Restored layer {layer + 1}/{text['num_hidden_layers']}", flush=True)
    ple_layer, = text["ple_layer_ids"]
    ngram_prefix = f"{TEXT_PREFIX}layers.{ple_layer - 1}.ple.ple_embedding.ngram_embedding."
    count = text["split_ngram_parts"]
    pending = [i for i in range(count) if not reuse(f"ngram-{i:03d}.safetensors")]
    for shard, weights in ngram_shards(codec, source, count, luts, pending):
        write(f"ngram-{shard:03d}.safetensors", {f"{ngram_prefix}shard_{shard}.weight": weights})
        if (shard + 1) % 8 == 0:
            print(f"Restored n-gram shards {shard + 1}/{count}", flush=True)
    expected = {key for key in load_json(reference_index)["weight_map"]
                if key.startswith(TEXT_PREFIX) or key == "lm_head.weight"}
    missing, extra = expected.difference(inventory), inventory.keys() - expected
    if missing or extra:
        raise ValueError(f"Restored tensor keys differ from Qwen4. Missing: {sorted(missing)}. Extra: {sorted(extra)}")
    for name in ("chat_template.jinja", "generation_config.json", "merges.txt",
                 "tokenizer.json", "tokenizer_config.json", "vocab.json"):
        shutil.copyfile(source / name, output / name)
    for name in ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json"):
        shutil.copyfile(vision_ir / name, output / name)
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    total_size = 0
    for name in set(inventory.values()):
        with (output / name).open("rb") as file:
            header_size = int.from_bytes(file.read(8), "little")
            total_size += file.seek(0, 2) - 8 - header_size
    index = output / "model.safetensors.index.json"
    temporary_index = index.with_suffix(".partial")
    temporary_index.write_text(
        json.dumps({"metadata": {"total_size": total_size}, "weight_map": inventory}, indent=2), encoding="utf-8"
    )
    temporary_index.replace(index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vision-ir", type=Path, required=True)
    parser.add_argument("--lamq-source", type=Path, required=True)
    parser.add_argument("--reference-index", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.lamq_source.resolve()))
    from runtime_cuda.qwen4 import codec

    set_num_threads(min(8, get_num_threads()))
    unpack(args.source, args.output, args.vision_ir, args.reference_index, codec)


if __name__ == "__main__":
    main()
