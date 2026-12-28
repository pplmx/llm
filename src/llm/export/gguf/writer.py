"""GGUF writer (GGUF v3 container).

The writer assembles header + metadata + tensor info + 32-byte-aligned
tensor data in memory and flushes it atomically (temp file + rename).
Tensor data is stored in row-major order; block-quantized types (Q4_0 /
Q8_0) quantize 32-element blocks along the last dimension.
"""

from __future__ import annotations

import io
import struct
from pathlib import Path
from typing import Any

import numpy as np

from llm.export.gguf.metadata import encode_metadata
from llm.export.gguf.quant import (
    quantize_q2_k,
    quantize_q3_k,
    quantize_q4_0,
    quantize_q4_k,
    quantize_q5_k,
    quantize_q6_k,
    quantize_q8_0,
)
from llm.export.gguf.spec import (
    EXPORT_TENSOR_TYPES,
    GGML_BLOCK_SIZE,
    GGML_K_BLOCK_SIZE,
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_HEADER_SIZE,
    GGUF_MAGIC,
    GGUF_VERSION,
    GGMLQuantizationType,
    GGUFError,
    align_up,
    can_quantize_k_shape,
    can_quantize_shape,
    parse_ggml_type,
)


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write ``payload`` to ``path`` atomically via temp + fsync + rename.

    Fsync is performed BEFORE the rename so a power-loss/crash right after
    ``write()`` returns can never leave the final name pointing at an
    un-flushed or partial inode. Mirrors the checkpoint
    manager's ``_fsync_file``/``_atomic_write_bytes`` pattern;
    the old code renamed with no fsync at all. Best-effort on filesystems
    that reject fsync of the directory.
    """
    import contextlib
    import os

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    # fsync on a READ-WRITE handle: Windows `os.fsync` rejects read-only handles
    # with EBADF (POSIX tolerates them); "rb+" keeps fsync-before-rename durable
    # on both platforms.
    with tmp.open("rb+") as f, contextlib.suppress(OSError):
        os.fsync(f.fileno())
    with contextlib.suppress(OSError):
        dir_fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    tmp.replace(path)


def _as_float32_array(data: Any) -> np.ndarray:
    """Coerce ``data`` (numpy array or torch tensor) to a contiguous float32 array.

    Torch tensors are duck-typed via ``detach``/``float``/``cpu`` so this
    module stays numpy-only; CUDA tensors and ``requires_grad`` tensors
    are handled transparently.
    """
    if hasattr(data, "detach"):
        data = data.detach().float().cpu()
    arr = np.asarray(data)
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"GGUF writer v1 only supports floating-point tensors, got dtype {arr.dtype}")
    arr = arr.astype(np.float32, copy=False)
    if not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr)
    return arr


def _interleave_blocks(scales: np.ndarray, data: np.ndarray) -> bytes:
    """Serialize ggml block tensors with the on-disk **interleaved** layout.

    ggml stores each 32-element block as a fixed-size C struct,
    ``[fp16 d][packed values]`` — ``block_q4_0`` is 18 bytes (2 fp16 scale +
    16 nibble bytes), ``block_q8_0`` is 34 bytes (2 fp16 scale + 32 int8).
    llama.cpp reads a quantized GGUF tensor by casting the whole payload to
    ``block_q4_0*``/``block_q8_0*`` and walking blocks, so scale and data
    must interleave **per block**. Storing all scales then all data — a
    layout that round-trips within this repo — misaligns every block for the
    wider GGUF ecosystem: llama.cpp reads block *k*'s scale from byte
    ``k*18`` (inside the data region) and produces garbage weights.
    """
    data_per_block = data.size // scales.size
    dtype = np.dtype([("d", "<f2"), ("qs", ("u1", data_per_block))])
    rec = np.zeros(scales.shape[0], dtype=dtype)
    rec["d"] = scales.astype(np.float16)
    rec["qs"] = np.asarray(data, dtype=np.uint8).reshape(scales.shape[0], data_per_block)
    return rec.tobytes()


def _encode_payload(arr: np.ndarray, ttype: GGMLQuantizationType) -> bytes:
    """Serialize a flat float32 array into the GGUF payload for ``ttype``.

    Non-finite values are REFUSED rather than written. A single NaN or Inf in a
    float32 tensor used to travel one of three ways, all bad: Q4_K threw
    ``cannot convert float NaN to integer`` (naming neither the tensor nor the
    cause), Q5_K and Q2_K SILENTLY swallowed it, and F32/F16 wrote it straight
    into the file. Measured on a block with one NaN: Q4_K returned a payload
    whose 256 decoded values were ALL NaN — one bad weight poisoning a whole
    block. A quantized export of a diverged checkpoint therefore either crashed
    with an unrelated message or produced a file that loads and generates
    garbage.
    """
    flat = arr.reshape(-1)
    if flat.size and not np.isfinite(flat).all():
        nonfinite = int((~np.isfinite(flat)).sum())
        raise GGUFError(
            f"cannot export non-finite weights as {ttype.name}: {nonfinite} of {flat.size} "
            "values are NaN or Inf. A diverged checkpoint has to be repaired before export — "
            "quantizing it would either crash mid-block or silently poison every value in the block."
        )
    if ttype == GGMLQuantizationType.F32:
        return flat.astype("<f4", copy=False).tobytes()
    if ttype == GGMLQuantizationType.F16:
        return flat.astype("<f2", copy=False).tobytes()
    if ttype == GGMLQuantizationType.Q4_0:
        packed, scales = quantize_q4_0(flat)
        return _interleave_blocks(scales, packed)
    if ttype == GGMLQuantizationType.Q2_K:
        return quantize_q2_k(flat).tobytes()
    if ttype == GGMLQuantizationType.Q3_K:
        return quantize_q3_k(flat).tobytes()
    if ttype == GGMLQuantizationType.Q8_0:
        values, scales = quantize_q8_0(flat)
        return _interleave_blocks(scales, values)
    if ttype == GGMLQuantizationType.Q4_K:
        return quantize_q4_k(flat).tobytes()
    if ttype == GGMLQuantizationType.Q5_K:
        return quantize_q5_k(flat).tobytes()
    if ttype == GGMLQuantizationType.Q6_K:
        return quantize_q6_k(flat).tobytes()
    raise GGUFError(f"unsupported GGML tensor type {ttype.name}")  # pragma: no cover


def _tensor_info_size(name: str, shape: tuple[int, ...]) -> int:
    """Serialized size of one tensor info record (name + dims + type + offset)."""
    return 8 + len(name.encode("utf-8")) + 4 + 8 * len(shape) + 4 + 8


def _encode_tensor_info(name: str, shape: tuple[int, ...], ttype: GGMLQuantizationType, offset: int) -> bytes:
    """Serialize one tensor info record; dimensions are stored reversed."""
    name_b = name.encode("utf-8")
    dims = tuple(reversed(shape))
    return (
        struct.pack("<Q", len(name_b))
        + name_b
        + struct.pack("<I", len(dims))
        + struct.pack(f"<{len(dims)}Q", *dims)
        + struct.pack("<IQ", ttype.value, offset)
    )


class GGUFWriter:
    """Incremental GGUF v3 writer.

    Usage::

        writer = GGUFWriter("model.gguf")
        writer.add_metadata("general.name", "tiny")
        writer.add_tensor("w", weight_numpy, ggml_type="q8_0")
        path = writer.write()
    """

    def __init__(
        self,
        output_path: str | Path,
        *,
        version: int = GGUF_VERSION,
        alignment: int = GGUF_DEFAULT_ALIGNMENT,
    ) -> None:
        if not 1 <= version <= GGUF_VERSION:
            raise ValueError(f"unsupported GGUF version {version} (supported 1..{GGUF_VERSION})")
        if alignment <= 0:
            raise ValueError(f"alignment must be positive, got {alignment}")
        if alignment < GGUF_DEFAULT_ALIGNMENT:
            # The GGUF spec fixes the default at 32; a smaller writer alignment
            # would emit a file whose tensors precede its data section.
            raise ValueError(f"alignment must be >= GGUF_DEFAULT_ALIGNMENT ({GGUF_DEFAULT_ALIGNMENT}), got {alignment}")
        if alignment & (alignment - 1):
            # GGUF records the alignment in ``general.alignment`` and the
            # reference reader requires a power of two.
            raise ValueError(f"alignment must be a power of two, got {alignment}")
        self.output_path = Path(output_path)
        self.version = version
        self.alignment = alignment
        self._metadata: dict[str, Any] = {}
        self._tensors: list[tuple[str, GGMLQuantizationType, tuple[int, ...], bytes]] = []

    def add_metadata(self, key: str, value: Any) -> None:
        """Register one metadata KV pair (later duplicates overwrite)."""
        if not isinstance(key, str) or not key:
            raise ValueError(f"metadata key must be a non-empty string, got {key!r}")
        encode_metadata({key: value})  # validate encodability early
        self._metadata[key] = value

    def add_tensor(
        self,
        name: str,
        data: Any,
        ggml_type: GGMLQuantizationType | str,
    ) -> None:
        """Register one tensor with an explicit GGML type.

        Args:
            name: Tensor name (must be unique).
            data: ``numpy`` array or ``torch`` tensor of floating dtype.
            ggml_type: One of ``F32`` / ``F16`` / ``Q4_0`` / ``Q8_0``
                (or a case-insensitive name like ``"q8_0"``).

        Raises:
            ValueError: For duplicate names, non-float input, or a
                block-quantized type whose last dimension is not a
                multiple of 32.
            GGUFError: For unsupported tensor types.
        """
        if not isinstance(name, str) or not name:
            raise ValueError(f"tensor name must be a non-empty string, got {name!r}")
        if any(existing == name for existing, _, _, _ in self._tensors):
            raise ValueError(f"duplicate tensor name {name!r}")
        ttype = ggml_type if isinstance(ggml_type, GGMLQuantizationType) else parse_ggml_type(str(ggml_type))
        if ttype not in EXPORT_TENSOR_TYPES:
            raise GGUFError(
                f"{ttype.name} is reader-supported but not exportable; "
                f"the writer emits {sorted(t.name for t in EXPORT_TENSOR_TYPES)}"
            )
        arr = _as_float32_array(data)
        if arr.ndim == 0:
            raise ValueError(f"tensor {name!r}: scalar tensors are not supported")
        if arr.size == 0:
            # An empty tensor is never a legitimate weight. In the quantized
            # types it also crashed with a raw ``ZeroDivisionError``
            # (``data_per_block = data.size // scales.size`` → ``0 // 0``)
            # deep inside block serialization (GGUF deep-dive finding #3).
            # Reject it up front so the export fails with a clear message.
            raise ValueError(f"tensor {name!r}: empty tensors (0 elements) are not supported")
        shape = tuple(int(d) for d in arr.shape)
        if ttype in (GGMLQuantizationType.Q4_0, GGMLQuantizationType.Q8_0) and not can_quantize_shape(shape):
            raise ValueError(
                f"tensor {name!r}: {ttype.name} requires the last dimension to be a multiple of "
                f"{GGML_BLOCK_SIZE} (got shape {shape})"
            )
        if ttype in (
            GGMLQuantizationType.Q2_K,
            GGMLQuantizationType.Q3_K,
            GGMLQuantizationType.Q4_K,
            GGMLQuantizationType.Q5_K,
            GGMLQuantizationType.Q6_K,
        ) and not can_quantize_k_shape(shape):
            raise ValueError(
                f"tensor {name!r}: {ttype.name} requires the last dimension to be a multiple of "
                f"{GGML_K_BLOCK_SIZE} (got shape {shape})"
            )
        payload = _encode_payload(arr, ttype)
        self._tensors.append((name, ttype, shape, payload))

    def write(self) -> Path:
        """Assemble and atomically write the GGUF file; returns the output path."""
        metadata = dict(self._metadata)
        if self.alignment != GGUF_DEFAULT_ALIGNMENT:
            # Readers derive the tensor-data start from ``general.alignment``;
            # without it a 64/256-byte-aligned file is parsed at the default
            # 32-byte stride and every tensor is read from the wrong offset.
            metadata.setdefault("general.alignment", self.alignment)
        metadata_bytes = encode_metadata(metadata)
        infos_size = sum(_tensor_info_size(name, shape) for name, _, shape, _ in self._tensors)
        data_start = align_up(GGUF_HEADER_SIZE + len(metadata_bytes) + infos_size, self.alignment)

        # ``GGUFTensorInfo.offset`` is RELATIVE to the data section, which is
        # what the reference gguf-py reader (and therefore llama.cpp) expects:
        # it computes ``data_start + offset`` itself. Writing absolute offsets
        # here — as this writer did — produces a file that only OUR reader can
        # open, because our reader treated the field as absolute to match. The
        # two bugs cancelled internally and the result was unreadable by the
        # reference implementation: gguf-py reported
        # ``cannot reshape array of size 1008 into shape (64,32)`` because it
        # looked 2208 bytes past the real payload.
        # The recorded ``offset`` is relative to the data section: the writer
        # emits ``data_start`` zero bytes before the payloads and readers add
        # the section start themselves.
        offset = 0
        entries: list[tuple[str, GGMLQuantizationType, tuple[int, ...], bytes, int]] = []
        for name, ttype, shape, payload in self._tensors:
            entries.append((name, ttype, shape, payload, offset))
            offset += align_up(len(payload), self.alignment)

        buf = io.BytesIO()
        buf.write(
            struct.pack(
                "<IIQQ",
                GGUF_MAGIC,
                self.version,
                len(self._tensors),
                len(metadata),
            )
        )
        buf.write(metadata_bytes)
        for name, ttype, shape, _, off in entries:
            buf.write(_encode_tensor_info(name, shape, ttype, off))
        buf.write(b"\x00" * (data_start - buf.tell()))
        for _, _, _, payload, _ in entries:
            buf.write(payload)
            buf.write(b"\x00" * (align_up(len(payload), self.alignment) - len(payload)))

        _atomic_write_bytes(self.output_path, buf.getvalue())
        return self.output_path
