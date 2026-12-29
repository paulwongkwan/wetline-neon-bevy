"""Convert reference GLBs with KHR_mesh_quantization + EXT_texture_webp into
standard glTF 2.0 GLBs that Bevy 0.20.1 (`bevy_gltf`) loads natively.

Preserves EXACT vertex counts, vertex order, primitive order, indices, nodes,
materials, skins, and animations so `ss4.bin` per-vertex AO indices match 1:1.

Usage:
    python tools/convert_glbs.py [--src reference/game/public/models] [--dst assets/models]
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import struct
import sys
from pathlib import Path

from PIL import Image

GLB_MAGIC = 0x46546C67
GLB_VERSION = 2
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

# glTF componentType info: (struct_char, byte_size, signed, max_val)
COMP_INFO = {
    5120: ("b", 1, True, 127.0),     # BYTE
    5121: ("B", 1, False, 255.0),    # UNSIGNED_BYTE
    5122: ("h", 2, True, 32767.0),   # SHORT
    5123: ("H", 2, False, 65535.0),  # UNSIGNED_SHORT
    5125: ("I", 4, False, 4294967295.0),  # UNSIGNED_INT
    5126: ("f", 4, True, 1.0),       # FLOAT
}

TYPE_COUNT = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}

# Vertex attribute types that should be dequantized to FLOAT (5126) when
# currently using integer types (excluding JOINTS_0 which must stay integer).
FLOAT_ATTRS = {"POSITION", "NORMAL", "TANGENT", "TEXCOORD_0", "TEXCOORD_1", "TEXCOORD_2", "COLOR_0"}


def pad4(buf: bytearray | bytes, fill: bytes = b"\x00") -> bytes:
    rem = len(buf) % 4
    if rem == 0:
        return bytes(buf)
    return bytes(buf) + fill * (4 - rem)


def read_accessor_values(gltf: dict, bin_data: bytes, acc_idx: int) -> list[tuple[float, ...]]:
    acc = gltf["accessors"][acc_idx]
    if "sparse" in acc:
        raise RuntimeError(f"Accessor {acc_idx} uses sparse data (unsupported here)")
    bv = gltf["bufferViews"][acc["bufferView"]]
    count = acc["count"]
    ctype = acc["componentType"]
    fmt_char, comp_size, is_signed, max_val = COMP_INFO[ctype]
    ncomp = TYPE_COUNT[acc["type"]]
    normalized = bool(acc.get("normalized", False))

    base_offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    elem_size = comp_size * ncomp
    stride = bv.get("byteStride", elem_size)
    unpack = struct.Struct("<" + fmt_char * ncomp).unpack_from

    out: list[tuple[float, ...]] = []
    for i in range(count):
        raw = unpack(bin_data, base_offset + i * stride)
        if ctype == 5126:
            out.append(raw)
        elif normalized:
            if is_signed:
                out.append(tuple(max(v / max_val, -1.0) for v in raw))
            else:
                out.append(tuple(v / max_val for v in raw))
        else:
            out.append(tuple(float(v) for v in raw))
    return out


def encode_float_accessor(
    values: list[tuple[float, ...]],
    attr_name: str,
) -> tuple[bytes, list[float] | None, list[float] | None]:
    ncomp = len(values[0]) if values else 0
    if attr_name == "NORMAL" and ncomp == 3:
        normed = []
        for x, y, z in values:
            l = math.sqrt(x * x + y * y + z * z)
            if l > 1e-8:
                normed.append((x / l, y / l, z / l))
            else:
                normed.append((0.0, 1.0, 0.0))
        values = normed
    elif attr_name == "TANGENT" and ncomp == 4:
        normed = []
        for x, y, z, w in values:
            l = math.sqrt(x * x + y * y + z * z)
            ws = -1.0 if w < 0.0 else 1.0
            if l > 1e-8:
                normed.append((x / l, y / l, z / l, ws))
            else:
                normed.append((1.0, 0.0, 0.0, ws))
        values = normed

    packer = struct.Struct("<" + "f" * ncomp)
    buf = bytearray(len(values) * packer.size)
    mins = [math.inf] * ncomp
    maxs = [-math.inf] * ncomp
    for i, tup in enumerate(values):
        packer.pack_into(buf, i * packer.size, *tup)
        for c, v in enumerate(tup):
            if v < mins[c]:
                mins[c] = v
            if v > maxs[c]:
                maxs[c] = v

    if values and attr_name == "POSITION":
        return bytes(buf), mins, maxs
    return bytes(buf), None, None


def convert_glb(src_path: Path, dst_path: Path) -> dict:
    data = src_path.read_bytes()
    if len(data) < 20:
        raise ValueError(f"{src_path}: truncated GLB")
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != GLB_VERSION:
        raise ValueError(f"{src_path}: bad GLB header")
    if length > len(data):
        raise ValueError(f"{src_path}: GLB length mismatch")

    offset = 12
    json_bytes = None
    bin_data = b""
    while offset < length:
        clen, ctype = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk = data[offset : offset + clen]
        offset += clen
        if ctype == CHUNK_JSON:
            json_bytes = chunk
        elif ctype == CHUNK_BIN:
            bin_data = chunk
    if json_bytes is None:
        raise ValueError(f"{src_path}: missing JSON chunk")

    gltf = json.loads(json_bytes.decode("utf-8"))

    # Identify vertex attribute accessors to dequantize to FLOAT (5126).
    dequant_accessors: dict[int, str] = {}
    orig_vert_counts: list[int] = []
    for mesh in gltf.get("meshes", []):
        for prim in mesh.get("primitives", []):
            attrs = prim.get("attributes", {})
            if "POSITION" in attrs:
                orig_vert_counts.append(gltf["accessors"][attrs["POSITION"]]["count"])
            for attr_name, acc_idx in attrs.items():
                if attr_name in FLOAT_ATTRS:
                    acc = gltf["accessors"][acc_idx]
                    if acc["componentType"] != 5126:
                        if acc_idx in dequant_accessors and dequant_accessors[acc_idx] != attr_name:
                            raise RuntimeError(
                                f"{src_path}: accessor {acc_idx} reused as {dequant_accessors[acc_idx]} and {attr_name}"
                            )
                        dequant_accessors[acc_idx] = attr_name

    # Identify image bufferViews to transcode WebP -> PNG.
    image_bvs: dict[int, bytes] = {}
    images_converted = 0
    for img in gltf.get("images", []):
        if img.get("mimeType") == "image/webp" and "bufferView" in img:
            bv_idx = img["bufferView"]
            bv = gltf["bufferViews"][bv_idx]
            bo = bv.get("byteOffset", 0)
            bl = bv["byteLength"]
            raw_webp = bin_data[bo : bo + bl]
            pil_img = Image.open(io.BytesIO(raw_webp))
            out_buf = io.BytesIO()
            pil_img.save(out_buf, format="PNG", compress_level=6)
            image_bvs[bv_idx] = out_buf.getvalue()
            img["mimeType"] = "image/png"
            images_converted += 1

    # Also update textures referencing EXT_texture_webp.
    for tex in gltf.get("textures", []):
        exts = tex.get("extensions")
        if isinstance(exts, dict) and "EXT_texture_webp" in exts:
            webp_ext = exts.pop("EXT_texture_webp")
            if "source" in webp_ext and "source" not in tex:
                tex["source"] = webp_ext["source"]
            if not exts:
                del tex["extensions"]

    # Map accessors to target bufferView usage cleanly so we can rebuild a
    # compact, 4-byte-aligned BIN chunk with zero stale references.
    new_bin = bytearray()
    new_bvs: list[dict] = []

    def append_bv(payload: bytes, target: int | None = None, stride: int | None = None) -> int:
        # Ensure 4-byte alignment inside BIN buffer (required by glTF 2.0 spec).
        pad_needed = (-len(new_bin)) % 4
        if pad_needed:
            new_bin.extend(b"\x00" * pad_needed)
        bv_offset = len(new_bin)
        new_bin.extend(payload)
        bv_obj: dict = {"buffer": 0, "byteOffset": bv_offset, "byteLength": len(payload)}
        if target is not None:
            bv_obj["target"] = target
        if stride is not None:
            bv_obj["byteStride"] = stride
        idx = len(new_bvs)
        new_bvs.append(bv_obj)
        return idx

    # Copy all original bufferViews first (replacing transcoded image bytes).
    # Keep track of which original bvs are still referenced by untouched accessors or images.
    bv_remap: dict[int, int] = {}
    for bv_idx, old_bv in enumerate(gltf.get("bufferViews", [])):
        if bv_idx in image_bvs:
            bv_remap[bv_idx] = append_bv(image_bvs[bv_idx])
        else:
            bo = old_bv.get("byteOffset", 0)
            bl = old_bv["byteLength"]
            raw = bin_data[bo : bo + bl]
            bv_remap[bv_idx] = append_bv(
                raw,
                target=old_bv.get("target"),
                stride=old_bv.get("byteStride"),
            )

    # Update image bufferView indices.
    for img in gltf.get("images", []):
        if "bufferView" in img:
            img["bufferView"] = bv_remap[img["bufferView"]]

    # Update accessors: dequantize flagged vertex attributes into fresh tightly-packed FLOAT bufferViews;
    # remap all others to their copied bufferView.
    attrs_dequantized = 0
    for acc_idx, acc in enumerate(gltf.get("accessors", [])):
        if acc_idx in dequant_accessors:
            attr_name = dequant_accessors[acc_idx]
            vals = read_accessor_values(gltf, bin_data, acc_idx)
            fbytes, mins, maxs = encode_float_accessor(vals, attr_name)
            new_bv_idx = append_bv(fbytes, target=34962)  # ARRAY_BUFFER
            acc["bufferView"] = new_bv_idx
            acc.pop("byteOffset", None)
            acc["componentType"] = 5126  # FLOAT
            acc.pop("normalized", None)
            if mins is not None and maxs is not None:
                acc["min"] = mins
                acc["max"] = maxs
            else:
                acc.pop("min", None)
                acc.pop("max", None)
            attrs_dequantized += 1
        elif "bufferView" in acc:
            acc["bufferView"] = bv_remap[acc["bufferView"]]

    # Replace bufferViews & strip unreferenced old interleaved bufferViews?
    # Note: keeping copied bufferViews keeps indices simple & guarantees zero broken refs;
    # for accessors that were ALL dequantized out of a bufferView, we drop only empty unused ones.
    used_bvs: set[int] = set()
    for acc in gltf.get("accessors", []):
        if "bufferView" in acc:
            used_bvs.add(acc["bufferView"])
    for img in gltf.get("images", []):
        if "bufferView" in img:
            used_bvs.add(img["bufferView"])

    # If any bufferView is unused, compact cleanly.
    if len(used_bvs) < len(new_bvs):
        compact_bin = bytearray()
        compact_bvs: list[dict] = []
        compact_map: dict[int, int] = {}
        for old_i, bv_obj in enumerate(new_bvs):
            if old_i not in used_bvs:
                continue
            pad_needed = (-len(compact_bin)) % 4
            if pad_needed:
                compact_bin.extend(b"\x00" * pad_needed)
            bo = bv_obj["byteOffset"]
            bl = bv_obj["byteLength"]
            new_off = len(compact_bin)
            compact_bin.extend(new_bin[bo : bo + bl])
            entry = dict(bv_obj)
            entry["byteOffset"] = new_off
            compact_map[old_i] = len(compact_bvs)
            compact_bvs.append(entry)
        for acc in gltf.get("accessors", []):
            if "bufferView" in acc:
                acc["bufferView"] = compact_map[acc["bufferView"]]
        for img in gltf.get("images", []):
            if "bufferView" in img:
                img["bufferView"] = compact_map[img["bufferView"]]
        new_bin = compact_bin
        new_bvs = compact_bvs

    gltf["bufferViews"] = new_bvs
    new_bin_padded = pad4(new_bin, b"\x00")
    gltf["buffers"] = [{"byteLength": len(new_bin_padded)}]

    # Strip EXT_texture_webp and KHR_mesh_quantization from extensionsUsed / extensionsRequired.
    strip_exts = {"EXT_texture_webp", "KHR_mesh_quantization"}
    for key in ("extensionsUsed", "extensionsRequired"):
        if key in gltf:
            kept = [e for e in gltf[key] if e not in strip_exts]
            if kept:
                gltf[key] = kept
            else:
                del gltf[key]

    # Serialize GLB cleanly with 4-byte padding.
    out_json = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    out_json_padded = pad4(out_json, b" ")

    total_len = 12 + 8 + len(out_json_padded) + 8 + len(new_bin_padded)
    out = bytearray()
    out.extend(struct.pack("<III", GLB_MAGIC, GLB_VERSION, total_len))
    out.extend(struct.pack("<II", len(out_json_padded), CHUNK_JSON))
    out.extend(out_json_padded)
    out.extend(struct.pack("<II", len(new_bin_padded), CHUNK_BIN))
    out.extend(new_bin_padded)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_bytes(out)

    # Verify the written GLB.
    v_data = dst_path.read_bytes()
    vmagic, vver, vlen = struct.unpack_from("<III", v_data, 0)
    assert vmagic == GLB_MAGIC and vver == GLB_VERSION and vlen == len(v_data)
    vjlen, vjtype = struct.unpack_from("<II", v_data, 12)
    assert vjtype == CHUNK_JSON and vjlen % 4 == 0
    vblen, vbtype = struct.unpack_from("<II", v_data, 20 + vjlen)
    assert vbtype == CHUNK_BIN and vblen % 4 == 0
    vg = json.loads(v_data[20 : 20 + vjlen].decode("utf-8"))
    for key in ("extensionsUsed", "extensionsRequired"):
        assert not (set(vg.get(key, [])) & strip_exts), f"{dst_path}: leftover ext in {key}"
    new_vert_counts = [
        vg["accessors"][prim["attributes"]["POSITION"]]["count"]
        for mesh in vg.get("meshes", [])
        for prim in mesh.get("primitives", [])
        if "POSITION" in prim.get("attributes", {})
    ]
    assert new_vert_counts == orig_vert_counts, f"{dst_path}: vertex count changed!"
    for mesh in vg.get("meshes", []):
        for prim in mesh.get("primitives", []):
            for attr_name, acc_idx in prim.get("attributes", {}).items():
                if attr_name in FLOAT_ATTRS:
                    assert vg["accessors"][acc_idx]["componentType"] == 5126
    for img in vg.get("images", []):
        assert img.get("mimeType") != "image/webp"

    return {
        "name": src_path.name,
        "verts": sum(orig_vert_counts),
        "dequantized": attrs_dequantized,
        "images_png": images_converted,
        "src_bytes": len(data),
        "dst_bytes": len(out),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path("reference/game/public/models"))
    parser.add_argument("--dst", type=Path, default=Path("assets/models"))
    args = parser.parse_args()

    glbs = sorted(args.src.glob("*.glb"))
    if not glbs:
        print(f"No GLBs found in {args.src}", file=sys.stderr)
        return 1

    print(f"Converting {len(glbs)} GLBs: {args.src} -> {args.dst}")
    total_src = total_dst = total_deq = total_img = 0
    for src in glbs:
        dst = args.dst / src.name
        info = convert_glb(src, dst)
        total_src += info["src_bytes"]
        total_dst += info["dst_bytes"]
        total_deq += info["dequantized"]
        total_img += info["images_png"]
        print(
            f"  {info['name']:<24} verts={info['verts']:>7}  "
            f"deq={info['dequantized']:>2}  png={info['images_png']:>2}  "
            f"{info['src_bytes']:>8} -> {info['dst_bytes']:>8} B"
        )
    print(
        f"OK: {len(glbs)} GLBs verified | dequantized={total_deq} accessors | "
        f"transcoded={total_img} webp->png | {total_src/1e6:.2f} -> {total_dst/1e6:.2f} MB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
