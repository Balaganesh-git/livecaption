"""Convert OpenAI's official Whisper checkpoints into CTranslate2 (faster-whisper) models.

faster-whisper normally downloads pre-converted models from Hugging Face. Some
networks block huggingface.co, so this module provides a fallback that only
needs OpenAI's public CDN and the openai/whisper GitHub repository:

* the ``.pt`` checkpoint is read with a restricted unpickler (no PyTorch needed,
  and no arbitrary code execution: only tensor-rebuilding globals are allowed),
* the weights are mapped onto CTranslate2's ``WhisperSpec``,
* a Hugging Face ``tokenizer.json`` is rebuilt from Whisper's tiktoken vocabulary.

Only multilingual models are supported (English-only ``*.en`` models use a
different vocabulary).
"""

from __future__ import annotations

import base64
import collections
import hashlib
import json
import os
import pickle
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

Log = Callable[[str], None]

_CDN = "https://openaipublic.azureedge.net/main/whisper/models"

# name -> (sha256, file name); from openai/whisper's whisper/__init__.py.
OPENAI_MODELS: Dict[str, Tuple[str, str]] = {
    "tiny": ("65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9", "tiny.pt"),
    "base": ("ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e", "base.pt"),
    "small": ("9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794", "small.pt"),
    "medium": ("345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1", "medium.pt"),
    "large-v1": ("e4b87e7e0bf463eb8e6956e646f1e277e901512310def2c24bf0e11bd3c28e9a", "large-v1.pt"),
    "large-v2": ("81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524", "large-v2.pt"),
    "large-v3": ("e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb", "large-v3.pt"),
    "large-v3-turbo": ("aff26ae408abcba5fbf8813c21e62b0941638c5f6eebfb145be0c9839262a19a", "large-v3-turbo.pt"),
}
ALIASES = {"large": "large-v3", "turbo": "large-v3-turbo"}

_TIKTOKEN_URL = (
    "https://raw.githubusercontent.com/openai/whisper/v20240930/whisper/assets/multilingual.tiktoken"
)
_TIKTOKEN_SHA256 = "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126"

# Cross-attention heads used for word timestamps (decoded from openai/whisper).
ALIGNMENT_HEADS: Dict[str, List[Tuple[int, int]]] = {
    "tiny": [(2, 2), (3, 0), (3, 2), (3, 3), (3, 4), (3, 5)],
    "base": [(3, 1), (4, 2), (4, 3), (4, 7), (5, 1), (5, 2), (5, 4), (5, 6)],
    "small": [(5, 3), (5, 9), (8, 0), (8, 4), (8, 7), (8, 8), (9, 0), (9, 7), (9, 9), (10, 5)],
    "medium": [(13, 15), (15, 4), (15, 15), (16, 1), (20, 0), (23, 4)],
    "large-v1": [(9, 19), (11, 2), (11, 4), (11, 17), (22, 7), (22, 11), (22, 17), (23, 2), (23, 15)],
    "large-v2": [
        (10, 12), (13, 17), (16, 11), (16, 12), (16, 13), (17, 15), (17, 16), (18, 4),
        (18, 11), (18, 19), (19, 11), (21, 2), (21, 3), (22, 3), (22, 9), (22, 12),
        (23, 5), (23, 7), (23, 13), (25, 5), (26, 1), (26, 12), (27, 15),
    ],
    "large-v3": [(7, 0), (10, 17), (12, 18), (13, 12), (16, 1), (17, 14), (19, 11), (21, 4), (24, 1), (25, 6)],
    "large-v3-turbo": [(2, 4), (2, 11), (3, 3), (3, 6), (3, 11), (3, 14)],
}

# Language tokens in Whisper's vocabulary order (not alphabetical).
LANGUAGES = (
    "en zh de es ru ko fr ja pt tr pl ca nl ar sv it id hi fi vi he uk el ms cs ro da hu ta no "
    "th ur hr bg lt la mi ml cy sk te fa lv bn sr az sl kn et mk br eu is hy ne mn bs kk sq sw "
    "gl mr pa si km sn yo so af oc ka be tg sd gu am yi lo uz fo ht ps tk nn mt sa lb my bo tl "
    "mg as tt haw ln ha ba jw su yue"
).split()


def canonical_name(name: str) -> str:
    return ALIASES.get(name, name)


def is_supported(name: str) -> bool:
    return canonical_name(name) in OPENAI_MODELS


# --------------------------------------------------------------------------- download


def _download(url: str, dest: Path, sha256: Optional[str], log: Log) -> Path:
    if dest.exists() and (sha256 is None or _sha256(dest) == sha256):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    log(f"Downloading {url}")
    digest = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done, next_report = 0, 0.1
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if total and done / total >= next_report:
                log(f"  {done / total:4.0%} of {total / 1e6:.0f} MB")
                next_report += 0.1
    if sha256 is not None and digest.hexdigest() != sha256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch for {url}")
    os.replace(tmp, dest)
    return dest


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- checkpoint


class _StorageType:
    def __init__(self, dtype):
        self.dtype = np.dtype(dtype)


_STORAGE_TYPES = {
    "HalfStorage": np.float16,
    "FloatStorage": np.float32,
    "DoubleStorage": np.float64,
}


def _rebuild_tensor_v2(storage, offset, size, stride, *_args):
    size = tuple(size)
    if not size:
        return np.array(storage[offset])
    itemsize = storage.itemsize
    view = np.lib.stride_tricks.as_strided(
        storage[offset:], shape=size, strides=tuple(s * itemsize for s in stride)
    )
    return np.ascontiguousarray(view)


def _rebuild_parameter(data, *_args):
    return data


class _CheckpointUnpickler(pickle.Unpickler):
    """Unpickler for torch zip checkpoints that only allows tensor reconstruction."""

    def __init__(self, fh, archive: zipfile.ZipFile, prefix: str):
        super().__init__(fh)
        self._archive = archive
        self._prefix = prefix
        self._storages: Dict[str, np.ndarray] = {}

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _rebuild_tensor_v2
        if (module, name) == ("torch._utils", "_rebuild_parameter"):
            return _rebuild_parameter
        if module == "torch" and name in _STORAGE_TYPES:
            return _StorageType(_STORAGE_TYPES[name])
        raise pickle.UnpicklingError(f"Refusing to load {module}.{name} from checkpoint")

    def persistent_load(self, pid):
        kind, storage_type, key, _location, _numel = pid
        if kind != "storage" or not isinstance(storage_type, _StorageType):
            raise pickle.UnpicklingError(f"Unsupported persistent id {pid!r}")
        if key not in self._storages:
            raw = self._archive.read(f"{self._prefix}/data/{key}")
            self._storages[key] = np.frombuffer(raw, dtype=storage_type.dtype)
        return self._storages[key]


def load_checkpoint(path: Path) -> Tuple[dict, Dict[str, np.ndarray]]:
    """Return ``(dims, state_dict)`` of an OpenAI Whisper ``.pt`` file as numpy arrays."""
    with zipfile.ZipFile(path) as archive:
        pkl = next(n for n in archive.namelist() if n.endswith("data.pkl"))
        prefix = pkl[: -len("/data.pkl")]
        with archive.open(pkl) as fh:
            checkpoint = _CheckpointUnpickler(fh, archive, prefix).load()
    return dict(checkpoint["dims"]), dict(checkpoint["model_state_dict"])


# --------------------------------------------------------------------------- tokenizer


def _bytes_to_unicode() -> Dict[int, str]:
    """GPT-2's reversible byte -> printable unicode mapping."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1))
    bs += list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _bpe_split(ranks: Dict[bytes, int], token: bytes, max_rank: int) -> List[bytes]:
    parts = [bytes([b]) for b in token]
    while True:
        best_idx, best_rank = None, None
        for i in range(len(parts) - 1):
            rank = ranks.get(parts[i] + parts[i + 1])
            if rank is not None and rank < max_rank and (best_rank is None or rank < best_rank):
                best_idx, best_rank = i, rank
        if best_idx is None:
            return parts
        parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]


def special_tokens(num_languages: int) -> List[str]:
    return [
        "<|endoftext|>",
        "<|startoftranscript|>",
        *[f"<|{code}|>" for code in LANGUAGES[:num_languages]],
        "<|translate|>",
        "<|transcribe|>",
        "<|startoflm|>",
        "<|startofprev|>",
        "<|nospeech|>",
        "<|notimestamps|>",
    ]


def build_tokenizer(tiktoken_file: Path, num_languages: int):
    """Build a Hugging Face tokenizer equivalent to Whisper's tiktoken encoding.

    Returns ``(tokenizer, tokens)`` where ``tokens`` lists the token strings by id
    (text tokens followed by the special tokens).
    """
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers

    ranks: Dict[bytes, int] = {}
    for line in tiktoken_file.read_text(encoding="ascii").splitlines():
        if line:
            token, rank = line.split()
            ranks[base64.b64decode(token)] = int(rank)

    byte_map = _bytes_to_unicode()

    def to_str(b: bytes) -> str:
        # Includes one empty placeholder token (id 50256). Keep it as "" like the
        # Hugging Face vocabulary: CTranslate2 uses its presence to recognise
        # multilingual models.
        return "".join(byte_map[x] for x in b)

    vocab = {to_str(tok): rank for tok, rank in ranks.items()}
    merges = []
    for tok, rank in sorted(ranks.items(), key=lambda item: item[1]):
        if len(tok) <= 1:
            continue
        pair = _bpe_split(ranks, tok, rank)
        if len(pair) != 2:
            raise RuntimeError(f"Cannot derive BPE merge for token rank {rank}")
        merges.append((to_str(pair[0]), to_str(pair[1])))

    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=merges, fuse_unk=False))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = decoders.ByteLevel()
    specials = special_tokens(num_languages)
    tokenizer.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in specials])
    tokens = [to_str(tok) for tok, _ in sorted(ranks.items(), key=lambda item: item[1])]
    if len(tokens) != len(ranks) or tokenizer.token_to_id(specials[0]) != len(tokens):
        raise RuntimeError("Unexpected Whisper vocabulary layout")
    return tokenizer, tokens + specials


# --------------------------------------------------------------------------- spec


def _sinusoids(length: int, channels: int, max_timescale: float = 10000) -> np.ndarray:
    log_inc = np.log(max_timescale) / (channels // 2 - 1)
    inv = np.exp(-log_inc * np.arange(channels // 2))
    scaled = np.arange(length)[:, None] * inv[None, :]
    return np.concatenate([np.sin(scaled), np.cos(scaled)], axis=1).astype(np.float32)


def build_spec(name: str, dims: dict, sd: Dict[str, np.ndarray], vocabulary: List[str], suppress: dict):
    from ctranslate2.converters.utils import fuse_linear
    from ctranslate2.specs import common_spec, whisper_spec

    def linear(spec, prefix):
        spec.weight = sd[prefix + "weight"]
        if prefix + "bias" in sd:
            spec.bias = sd[prefix + "bias"]

    def norm(spec, prefix):
        spec.gamma = sd[prefix + "weight"]
        spec.beta = sd[prefix + "bias"]

    def qkv(prefix):
        layers = [common_spec.LinearSpec() for _ in range(3)]
        for layer, part in zip(layers, ("query", "key", "value")):
            linear(layer, f"{prefix}{part}.")
        return layers

    def self_attention(spec, prefix):
        fuse_linear(spec.linear[0], qkv(prefix))
        linear(spec.linear[-1], prefix + "out.")

    def cross_attention(spec, prefix):
        q, k, v = qkv(prefix)
        fuse_linear(spec.linear[0], [q])
        fuse_linear(spec.linear[1], [k, v])
        linear(spec.linear[-1], prefix + "out.")

    def ffn(spec, prefix):
        linear(spec.linear_0, prefix + "mlp.0.")
        linear(spec.linear_1, prefix + "mlp.2.")
        norm(spec.layer_norm, prefix + "mlp_ln.")

    spec = whisper_spec.WhisperSpec(
        dims["n_audio_layer"], dims["n_audio_head"], dims["n_text_layer"], dims["n_text_head"]
    )

    enc = spec.encoder
    linear(enc.conv1, "encoder.conv1.")
    linear(enc.conv2, "encoder.conv2.")
    enc.position_encodings.encodings = sd.get("encoder.positional_embedding")
    if enc.position_encodings.encodings is None:
        enc.position_encodings.encodings = _sinusoids(dims["n_audio_ctx"], dims["n_audio_state"])
    norm(enc.layer_norm, "encoder.ln_post.")
    for i, layer in enumerate(enc.layer):
        p = f"encoder.blocks.{i}."
        self_attention(layer.self_attention, p + "attn.")
        norm(layer.self_attention.layer_norm, p + "attn_ln.")
        ffn(layer.ffn, p)

    dec = spec.decoder
    dec.embeddings.weight = sd["decoder.token_embedding.weight"]
    dec.position_encodings.encodings = sd["decoder.positional_embedding"]
    norm(dec.layer_norm, "decoder.ln.")
    for i, layer in enumerate(dec.layer):
        p = f"decoder.blocks.{i}."
        self_attention(layer.self_attention, p + "attn.")
        norm(layer.self_attention.layer_norm, p + "attn_ln.")
        cross_attention(layer.attention, p + "cross_attn.")
        norm(layer.attention.layer_norm, p + "cross_attn_ln.")
        ffn(layer.ffn, p)
    dec.projection.weight = sd["decoder.token_embedding.weight"]

    num_languages = dims["n_vocab"] - 51765 - 1
    sot = 50258
    spec.config.suppress_ids = suppress["suppress_ids"]
    spec.config.suppress_ids_begin = suppress["suppress_ids_begin"]
    spec.config.lang_ids = list(range(sot + 1, sot + 1 + num_languages))
    heads = ALIGNMENT_HEADS.get(name)
    if heads is None:
        n_layers, n_heads = dims["n_text_layer"], dims["n_text_head"]
        heads = [(layer, h) for layer in range(n_layers // 2, n_layers) for h in range(n_heads)]
    spec.config.alignment_heads = [list(h) for h in heads]
    spec.register_vocabulary(vocabulary)
    return spec


def _suppress_ids(tokenizer) -> dict:
    from faster_whisper.tokenizer import Tokenizer as FWTokenizer

    fw = FWTokenizer(tokenizer, multilingual=True, task="transcribe", language="en")
    extra = [fw.sot, fw.translate, fw.transcribe, fw.sot_lm, fw.sot_prev, fw.no_speech]
    return {
        "suppress_ids": sorted(set(fw.non_speech_tokens) | set(extra)),
        "suppress_ids_begin": [220, fw.eot],
    }


# --------------------------------------------------------------------------- entry point


def convert_openai_model(
    name: str,
    output_dir: Path,
    *,
    download_dir: Optional[Path] = None,
    checkpoint: Optional[Path] = None,
    quantization: str = "float16",
    keep_checkpoint: bool = False,
    log: Log = print,
) -> Path:
    """Download (if needed) and convert an OpenAI Whisper model into ``output_dir``."""
    from ctranslate2.converters.converter import Converter

    name = canonical_name(name)
    if name not in OPENAI_MODELS:
        raise ValueError(
            f"Model {name!r} cannot be fetched from OpenAI; choose one of {', '.join(OPENAI_MODELS)}"
        )
    output_dir = Path(output_dir)
    download_dir = Path(download_dir or output_dir.parent / "_downloads")
    sha, filename = OPENAI_MODELS[name]
    if checkpoint is None:
        checkpoint = _download(f"{_CDN}/{sha}/{filename}", download_dir / filename, sha, log)
    tiktoken = _download(_TIKTOKEN_URL, download_dir / "multilingual.tiktoken", _TIKTOKEN_SHA256, log)

    log(f"Converting {name} to CTranslate2 format (one-time)...")
    dims, state = load_checkpoint(Path(checkpoint))
    num_languages = dims["n_vocab"] - 51765 - 1
    tokenizer, vocabulary = build_tokenizer(tiktoken, num_languages)
    vocabulary += ["<|%.2f|>" % (i * 0.02) for i in range(dims["n_vocab"] - len(vocabulary))]
    spec = build_spec(name, dims, state, vocabulary, _suppress_ids(tokenizer))

    class _SpecConverter(Converter):
        def _load(self):
            return spec

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=output_dir.parent))
    try:
        _SpecConverter().convert(str(tmp), quantization=quantization, force=True)
        tokenizer.save(str(tmp / "tokenizer.json"))
        (tmp / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "feature_size": dims["n_mels"],
                    "sampling_rate": 16000,
                    "hop_length": 160,
                    "chunk_length": 30,
                    "n_fft": 400,
                },
                indent=2,
            )
        )
        if output_dir.exists():
            shutil.rmtree(output_dir)
        os.replace(tmp, output_dir)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    if not keep_checkpoint and checkpoint.parent == download_dir:
        checkpoint.unlink(missing_ok=True)
    log(f"Model ready: {output_dir}")
    return output_dir
