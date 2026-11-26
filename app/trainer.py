"""Deterministic softmax linear classifier training with checkpointing.

The trainer implements momentum SGD on a linear (softmax) classifier for
handwritten digits read from a labelled pixel CSV.  Every batch update is
followed by an *atomic* checkpoint write, so a process that dies while a
checkpoint is being written leaves the previous complete checkpoint intact.

Memory model
------------
The full pixel matrix is never materialized: validation parses the CSV one
batch-sized chunk at a time and only batch-level pixel buffers are live.
Labels and the byte-offset index of every data row are streamed row by row
into small staging files (``labels.int64.bin`` / ``row_index.int64.bin``)
and memory-mapped afterwards.  During training the persisted shuffle
permutation names the samples of each batch and the index is used to seek
directly to exactly those rows, so peak pixel memory stays at one batch
even when the complete matrix would not fit in memory.

Determinism contract
--------------------
For an identical CSV file, seed and number of epochs, an uninterrupted run and
a run interrupted (even repeatedly, including mid-write) and resumed produce
byte-for-byte identical final weights.  This is achieved by:

* a single, fully seeded :class:`numpy.random.Generator` whose state is
  persisted in every checkpoint;
* fixed float64 arithmetic with a fixed batch size, learning rate and
  momentum;
* resuming by replaying nothing -- the exact RNG state and momentum buffers
  are restored from the last complete checkpoint;
* gathering each batch in permutation order and reproducing the exact
  float64 values the in-memory loader produced.
"""

from __future__ import annotations

# Keep the BLAS runtimes single-threaded before numpy (and therefore
# OpenBLAS) is imported.  Batches are tiny (32 rows), so extra threads only
# add virtual-memory/stack overhead and a source of reduction-order noise;
# an operator's explicit environment still wins via setdefault.
import os  # noqa: E402

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
             "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import hashlib
import io
import json
import shutil
import tempfile
import threading
import uuid
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Fixed hyper-parameters (part of the determinism contract)
# ---------------------------------------------------------------------------
BATCH_SIZE = 32
LEARNING_RATE = 0.1
MOMENTUM = 0.9
PIXEL_SCALE = 255.0
NUM_CLASSES = 10

CHECKPOINT_NAME = "checkpoint.npz"
STATUS_NAME = "status.json"

# Streaming staging files (row-wise labels and byte-offset row index).
LABELS_NAME = "labels.int64.bin"
INDEX_NAME = "row_index.int64.bin"

# How many CSV physical lines are parsed at once while validating/hashing.
# Kept at one training batch so only batch-level pixel buffers are live.
STREAM_CHUNK_LINES = BATCH_SIZE

# Crash-injection points (used by the test-suite only).
CRASH_AFTER_SAVE = "after_save"
CRASH_DURING_SAVE = "during_save"


class TrainingError(ValueError):
    """Raised for invalid user input or an incompatible resume request."""


# ---------------------------------------------------------------------------
# CSV loading / hashing
# ---------------------------------------------------------------------------
def load_csv(path: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a labelled pixel CSV.

    The first column is the integer label (0..9); every remaining column is a
    pixel value (0..255).  Rows must all have the same column count.

    Returns ``(labels, pixels)`` where ``pixels`` is float64 in [0, 1].

    This is the original whole-file loader and is kept as the canonical
    parsing/fingerprint reference.  The training path itself uses
    :func:`stream_validate_csv`, which has the same validation rules and
    fingerprint but never holds the whole pixel matrix.
    """
    try:
        raw = np.loadtxt(path, delimiter=",", dtype=np.float64, ndmin=2)
    except OSError as exc:
        raise TrainingError(f"无法读取 CSV 文件: {exc}") from exc
    except ValueError as exc:
        raise TrainingError(
            f"CSV 解析失败（需要纯数字、逗号分隔、每行列数一致）: {exc}"
        ) from exc

    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] < 2:
        raise TrainingError("CSV 至少需要一行样本，且每行包含标签列和像素列")

    labels = raw[:, 0]
    if np.any(labels != np.round(labels)):
        raise TrainingError("标签列必须是 0-9 的整数")
    labels = labels.astype(np.int64)
    if labels.min() < 0 or labels.max() >= NUM_CLASSES:
        raise TrainingError(f"标签必须落在 0..{NUM_CLASSES - 1} 范围内")

    pixels = raw[:, 1:]
    if np.isnan(pixels).any() or np.isinf(pixels).any():
        raise TrainingError("像素数据包含 NaN 或无穷大")
    if pixels.min() < 0.0 or pixels.max() > PIXEL_SCALE:
        raise TrainingError("像素值必须落在 0..255 范围内")

    pixels = pixels / PIXEL_SCALE
    return labels, np.ascontiguousarray(pixels)


def fingerprint(labels: np.ndarray, pixels: np.ndarray) -> str:
    """Stable content fingerprint of the parsed training data.

    Hashing the parsed (canonical) arrays rather than raw text means line
    ending or whitespace differences that do not change the data do not break
    resume, while any changed value, sample or column always does.
    """
    h = hashlib.sha256()
    h.update(str(labels.shape[0]).encode())
    h.update(labels.astype(np.int64).tobytes())
    h.update(pixels.astype(np.float64).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Streaming CSV validation / indexing / batch gathering
# ---------------------------------------------------------------------------
def _ensure_newline(line: bytes) -> bytes:
    """Make a raw physical line safe to concatenate with other lines.

    ``readline()`` keeps the trailing newline except on the final line of a
    file that lacks one; without appending it, joining that line before
    another row would merge the two rows.
    """
    if not line.endswith(b"\n"):
        return line + b"\n"
    return line


def _loadtxt_bytes(block: bytes) -> np.ndarray:
    try:
        arr = np.loadtxt(io.BytesIO(block), delimiter=",",
                         dtype=np.float64, ndmin=2)
    except ValueError as exc:
        raise TrainingError(
            "CSV 解析失败（需要纯数字、逗号分隔、每行列数一致）: "
            f"{exc}"
        ) from exc
    except OSError as exc:  # pragma: no cover - BytesIO reads do not fail
        raise TrainingError(f"无法读取 CSV 文件: {exc}") from exc
    return np.asarray(arr, dtype=np.float64)


def _parse_chunk(chunk: list[tuple[int, bytes]]
                 ) -> tuple[np.ndarray, list[int]]:
    """Parse a chunk of physical lines and map parsed rows to byte offsets.

    The fast path parses the joined chunk with the same ``np.loadtxt`` call
    the whole-file loader uses.  When ``loadtxt`` dropped lines (empty or
    comment lines), each physical line is parsed on its own so only genuine
    data rows get an index entry.
    """
    if not chunk:
        return np.empty((0, 0), dtype=np.float64), []

    block = b"".join(_ensure_newline(line) for _, line in chunk)
    arr = _loadtxt_bytes(block)

    if arr.shape[0] == len(chunk):
        return arr, [off for off, _ in chunk]

    rows: list[np.ndarray] = []
    offsets: list[int] = []
    for off, line in chunk:
        one = _loadtxt_bytes(_ensure_newline(line))
        if one.shape[0] == 0:
            # Empty / comment-only line skipped by loadtxt.
            continue
        rows.append(np.asarray(one, dtype=np.float64).reshape(1, -1))
        offsets.append(off)

    if rows:
        return np.concatenate(rows, axis=0), offsets
    return np.empty((0, 0), dtype=np.float64), []


def _validate_values(arr: np.ndarray, expected_cols: Optional[int]) -> int:
    """Apply the original :func:`load_csv` value rules to one parsed chunk.

    Returns the (possibly newly established) total column count.
    """
    if arr.shape[0] == 0:
        return expected_cols  # type: ignore[return-value]

    cols = int(arr.shape[1])
    if expected_cols is None:
        expected_cols = cols
    elif cols != expected_cols:
        raise TrainingError(
            "CSV 解析失败（需要纯数字、逗号分隔、每行列数一致）: "
            f"期望每行 {expected_cols} 列，实际发现 {cols} 列"
        )

    # Mirrors the whole-file loader's shape guard, which runs before any
    # label/pixel value checks (and avoids reducing a zero-width array).
    if cols < 2:
        raise TrainingError(
            "CSV 至少需要一行样本，且每行包含标签列和像素列")

    labels = arr[:, 0]
    if np.any(labels != np.round(labels)):
        raise TrainingError("标签列必须是 0-9 的整数")
    labels_i = labels.astype(np.int64)
    if labels_i.min() < 0 or labels_i.max() >= NUM_CLASSES:
        raise TrainingError(f"标签必须落在 0..{NUM_CLASSES - 1} 范围内")

    pixels = arr[:, 1:]
    if np.isnan(pixels).any() or np.isinf(pixels).any():
        raise TrainingError("像素数据包含 NaN 或无穷大")
    if pixels.min() < 0.0 or pixels.max() > PIXEL_SCALE:
        raise TrainingError("像素值必须落在 0..255 范围内")

    return expected_cols


def _stream_fingerprint(csv_path: str, n_samples: int, n_features: int,
                        labels_path: str, index_path: str) -> str:
    """Compute the legacy fingerprint without materializing pixels."""
    h = hashlib.sha256()
    h.update(str(n_samples).encode())

    # All labels first, exactly like fingerprint().
    with open(labels_path, "rb") as lf:
        while True:
            block = lf.read(1 << 20)
            if not block:
                break
            h.update(block)

    # Then every normalized pixel row in CSV row order.
    offsets = np.memmap(index_path, dtype=np.int64, mode="r",
                        shape=(n_samples,))
    try:
        with open(csv_path, "rb") as fh:
            for start in range(0, n_samples, STREAM_CHUNK_LINES):
                oo = np.asarray(offsets[start:start + STREAM_CHUNK_LINES],
                                dtype=np.int64)
                lines = []
                for off in oo:
                    fh.seek(int(off))
                    lines.append(_ensure_newline(fh.readline()))
                arr = _loadtxt_bytes(b"".join(lines))
                pixels = arr[:, 1:] / PIXEL_SCALE
                h.update(np.ascontiguousarray(pixels,
                                             dtype=np.float64).tobytes())
    finally:
        mm = getattr(offsets, "_mmap", None)
        if mm is not None:
            mm.close()

    return h.hexdigest()


class CsvDataset:
    """Row-wise label/index store and direct per-batch row access.

    Labels and byte offsets are memory-mapped from staging files, so resident
    memory stays proportional to one batch plus the shuffle permutation.
    """

    def __init__(self, csv_path: str, staging_dir: str,
                 n_samples: int, n_features: int, csv_hash: str):
        self.csv_path = csv_path
        self.staging_dir = staging_dir
        self.n_samples = int(n_samples)
        self.n_features = int(n_features)
        self.csv_hash = csv_hash
        self.labels_path = os.path.join(staging_dir, LABELS_NAME)
        self.index_path = os.path.join(staging_dir, INDEX_NAME)

        self.labels = np.memmap(self.labels_path, dtype=np.int64, mode="r",
                                shape=(self.n_samples,))
        self.offsets = np.memmap(self.index_path, dtype=np.int64, mode="r",
                                 shape=(self.n_samples,))
        self._fh = open(csv_path, "rb")

    # -- batch gathering ----------------------------------------------------
    def read_batch(self, indices: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray]:
        """Read exactly the rows named by ``indices`` in that order.

        The returned augmented batch is bit-compatible with slicing the old
        in-memory ``augmented[perm]`` array, which keeps training weights
        byte-for-byte identical to the pre-streaming implementation.
        """
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        offsets = np.asarray(self.offsets[idx], dtype=np.int64)

        lines = []
        for off in offsets:
            self._fh.seek(int(off))
            line = self._fh.readline()
            if not line:  # pragma: no cover - index comes from a full scan
                raise TrainingError("CSV 行索引已失效，请重新上传该 CSV")
            lines.append(_ensure_newline(line))

        raw = _loadtxt_bytes(b"".join(lines))

        batch_x = np.empty((idx.shape[0], self.n_features + 1),
                           dtype=np.float64)
        # Same strided-source / float64 division as the whole-file loader.
        np.divide(raw[:, 1:], PIXEL_SCALE, out=batch_x[:, :self.n_features])
        batch_x[:, self.n_features] = 1.0
        batch_y = np.asarray(self.labels[idx], dtype=np.int64)
        return batch_x, batch_y

    # -- cleanup ------------------------------------------------------------
    def close(self) -> None:
        fh = getattr(self, "_fh", None)
        if fh is not None and not fh.closed:
            fh.close()
        for name in ("labels", "offsets"):
            mm = getattr(getattr(self, name, None), "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except (BufferError, OSError):
                    pass

    def remove_staging_files(self) -> None:
        self.close()
        for path in (self.labels_path, self.index_path):
            try:
                if os.path.exists(path):
                    os.unlink(path)
            except OSError:
                pass


def stream_validate_csv(csv_path: str, staging_dir: str) -> CsvDataset:
    """Validate the whole CSV with the legacy rules and build the row index.

    Only batch-sized pixel buffers are held in memory.  Labels and row byte
    offsets are appended to staging files as rows are accepted.  When this
    returns without raising, *every* row has been parsed and validated and
    the dataset is ready to train.
    """
    os.makedirs(staging_dir, exist_ok=True)
    labels_path = os.path.join(staging_dir, LABELS_NAME)
    index_path = os.path.join(staging_dir, INDEX_NAME)

    n_samples = 0
    expected_cols: Optional[int] = None

    try:
        csv_fh = open(csv_path, "rb")
    except OSError as exc:
        raise TrainingError(f"无法读取 CSV 文件: {exc}") from exc

    try:
        with csv_fh, open(labels_path, "wb") as labels_fh, \
                open(index_path, "wb") as index_fh:
            chunk: list[tuple[int, bytes]] = []

            def _flush() -> None:
                nonlocal n_samples, expected_cols
                if not chunk:
                    return
                arr, offsets = _parse_chunk(chunk)
                if arr.shape[0]:
                    expected_cols = _validate_values(arr, expected_cols)
                    chunk_labels = arr[:, 0].astype(np.int64)
                    labels_fh.write(np.ascontiguousarray(
                        chunk_labels, dtype=np.int64).tobytes())
                    index_fh.write(np.asarray(
                        offsets, dtype=np.int64).tobytes())
                    n_samples += int(arr.shape[0])
                chunk.clear()

            while True:
                try:
                    off = csv_fh.tell()
                    line = csv_fh.readline()
                except OSError as exc:
                    raise TrainingError(f"无法读取 CSV 文件: {exc}") from exc
                if line == b"":
                    break
                chunk.append((int(off), line))
                if len(chunk) >= STREAM_CHUNK_LINES:
                    _flush()
            _flush()

            labels_fh.flush()
            index_fh.flush()
            os.fsync(labels_fh.fileno())
            os.fsync(index_fh.fileno())
    except TrainingError:
        for path in (labels_path, index_path):
            try:
                if os.path.exists(path):
                    os.unlink(path)
            except OSError:
                pass
        raise

    if n_samples == 0 or expected_cols is None or expected_cols < 2:
        for path in (labels_path, index_path):
            try:
                if os.path.exists(path):
                    os.unlink(path)
            except OSError:
                pass
        raise TrainingError(
            "CSV 至少需要一行样本，且每行包含标签列和像素列")

    n_features = expected_cols - 1
    data_hash = _stream_fingerprint(
        csv_path, n_samples, n_features, labels_path, index_path)

    return CsvDataset(csv_path, staging_dir, n_samples, n_features, data_hash)


def remove_staging_files(staging_dir: str) -> None:
    """Best-effort removal of the row-wise label/index staging files."""
    for name in (LABELS_NAME, INDEX_NAME):
        path = os.path.join(staging_dir, name)
        try:
            if os.path.exists(path):
                os.unlink(path)
        except OSError:
            pass


class InMemoryDataset:
    """Compatibility wrapper around the old ``(labels, pixels)`` arrays.

    Exposes the same :meth:`read_batch` interface as :class:`CsvDataset` so
    callers/direct tests that still drive ``Trainer._run(labels, pixels,
    state)`` keep the legacy behaviour.
    """

    def __init__(self, labels: np.ndarray, pixels: np.ndarray):
        labels = np.asarray(labels, dtype=np.int64)
        pixels = np.ascontiguousarray(pixels, dtype=np.float64)
        self.labels = labels
        self.n_samples = int(pixels.shape[0])
        self.n_features = int(pixels.shape[1])
        ones = np.ones((self.n_samples, 1), dtype=np.float64)
        self.augmented = np.concatenate([pixels, ones], axis=1)

    def read_batch(self, indices: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray]:
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        batch_x = np.ascontiguousarray(self.augmented[idx])
        return batch_x, np.asarray(self.labels[idx], dtype=np.int64)

    def close(self) -> None:  # pragma: no cover - trivial
        pass

    def remove_staging_files(self) -> None:  # pragma: no cover - trivial
        pass


# ---------------------------------------------------------------------------
# Training state
# ---------------------------------------------------------------------------
@dataclass
class TrainState:
    """Everything needed to (re)start training deterministically."""

    csv_hash: str
    seed: int
    epochs: int
    n_samples: int
    n_features: int
    rng_state: tuple  # numpy Generator bit-generator state
    weights: np.ndarray  # shape (n_features + 1, NUM_CLASSES), last row = bias
    velocity: np.ndarray  # same shape as weights
    # Sample order of the epoch currently in progress. Persisting it means a
    # resume never re-draws the permutation, so the RNG stream (and therefore
    # every later epoch's shuffle) stays identical to an uninterrupted run.
    current_perm: Optional[np.ndarray] = None
    epoch: int = 0  # fully completed epochs
    batch: int = 0  # batches completed within the current (in-progress) epoch
    total_batches_saved: int = 0
    finished: bool = False

    @classmethod
    def initial(cls, csv_hash: str, seed: int, epochs: int,
                labels: Optional[np.ndarray] = None,
                pixels: Optional[np.ndarray] = None,
                n_samples: Optional[int] = None,
                n_features: Optional[int] = None) -> "TrainState":
        # Backwards-compatible with the old (labels, pixels) positional form.
        if pixels is not None:
            n_features = int(pixels.shape[1])
            n_samples = int(pixels.shape[0])
        if n_samples is None or n_features is None:
            raise TypeError(
                "TrainState.initial requires pixels or both n_samples and "
                "n_features")
        rng = np.random.default_rng(seed)
        # Deterministic weight init drawn from the same RNG stream used for
        # shuffling, so the whole run is a function of the seed alone.
        weights = (rng.standard_normal(
            (n_features + 1, NUM_CLASSES), dtype=np.float64) * 0.01)
        return cls(
            csv_hash=csv_hash,
            seed=int(seed),
            epochs=int(epochs),
            n_samples=int(n_samples),
            n_features=int(n_features),
            rng_state=rng.bit_generator.state,
            weights=weights,
            velocity=np.zeros_like(weights),
        )


def _softmax_cross_entropy_grad(batch_x: np.ndarray, batch_y: np.ndarray,
                                weights: np.ndarray) -> np.ndarray:
    """Mean softmax cross-entropy gradient w.r.t. the augmented weight matrix.

    ``batch_x`` is already augmented with a trailing constant-1 column.
    """
    logits = batch_x @ weights
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(batch_y.shape[0]), batch_y] -= 1.0
    return (batch_x.T @ probs) / batch_y.shape[0]


class Trainer:
    """Owns the training directory, its checkpoint and the worker thread."""

    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        self.checkpoint_path = os.path.join(data_dir, CHECKPOINT_NAME)
        self.status_path = os.path.join(data_dir, STATUS_NAME)
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._error: Optional[str] = None
        self._crash_point: Optional[str] = None
        # Identity of the worker run owned by *this* process. A status file
        # carrying a different id is guaranteed to be a stale leftover from a
        # process that crashed, so its "running" flag cannot be trusted.
        self._run_id: Optional[str] = None
        os.makedirs(data_dir, exist_ok=True)

    # -- checkpoint I/O ----------------------------------------------------
    def save_checkpoint(self, state: TrainState) -> None:
        """Atomically persist the checkpoint (tmp file + fsync + rename)."""
        payload = dict(
            csv_hash=state.csv_hash,
            seed=np.int64(state.seed),
            epochs=np.int64(state.epochs),
            n_samples=np.int64(state.n_samples),
            n_features=np.int64(state.n_features),
            weights=state.weights,
            velocity=state.velocity,
            current_perm=(-1 if state.current_perm is None
                          else state.current_perm),
            epoch=np.int64(state.epoch),
            batch=np.int64(state.batch),
            total_batches_saved=np.int64(state.total_batches_saved),
            finished=np.bool_(state.finished),
            rng_state=json.dumps(_jsonable(state.rng_state)),
        )
        fd, tmp_path = tempfile.mkstemp(
            prefix=".checkpoint.", suffix=".tmp", dir=self.data_dir)
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(fh, **payload)
                fh.flush()
                os.fsync(fh.fileno())
            if self._crash_point == CRASH_DURING_SAVE:
                # Simulate the process dying after the tmp file is on disk but
                # before the atomic rename.  The previous checkpoint survives.
                os._exit(7)
            os.replace(tmp_path, self.checkpoint_path)
            # Durable rename.
            dir_fd = os.open(self.data_dir, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def load_checkpoint(self) -> Optional[TrainState]:
        if not os.path.exists(self.checkpoint_path):
            return None
        try:
            with np.load(self.checkpoint_path, allow_pickle=False) as data:
                rng_state = _restore_rng_state(
                    json.loads(str(data["rng_state"])))
                state = TrainState(
                    csv_hash=str(data["csv_hash"]),
                    seed=int(data["seed"]),
                    epochs=int(data["epochs"]),
                    n_samples=int(data["n_samples"]),
                    n_features=int(data["n_features"]),
                    rng_state=rng_state,
                    weights=np.array(data["weights"], dtype=np.float64),
                    velocity=np.array(data["velocity"], dtype=np.float64),
                    current_perm=(None if int(np.asarray(
                        data["current_perm"]).flat[0]) == -1
                        else np.array(data["current_perm"], dtype=np.int64)),
                    epoch=int(data["epoch"]),
                    batch=int(data["batch"]),
                    total_batches_saved=int(data["total_batches_saved"]),
                    finished=bool(data["finished"]),
                )
        except (OSError, ValueError, KeyError, EOFError) as exc:
            # Corrupt/partial file: treat as no checkpoint rather than crash.
            raise TrainingError(
                f"检查点文件已损坏，无法恢复: {exc}") from exc
        return state

    def _write_status(self, state: TrainState, running: bool,
                      error: Optional[str]) -> None:
        status = {
            "run_id": self._run_id,
            "running": running,
            "finished": state.finished,
            "error": error,
            "csv_hash": state.csv_hash,
            "seed": state.seed,
            "epochs": state.epochs,
            "epoch": state.epoch,
            "batch_in_epoch": state.batch,
            "batches_per_epoch": int(
                np.ceil(state.n_samples / BATCH_SIZE)),
            "total_batches_saved": state.total_batches_saved,
            "n_samples": state.n_samples,
            "n_features": state.n_features,
            "has_weights": state.finished,
        }
        fd, tmp_path = tempfile.mkstemp(
            prefix=".status.", suffix=".tmp", dir=self.data_dir)
        try:
            with os.fdopen(fd, "w") as fh:
                json.dump(status, fh)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, self.status_path)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    # -- public control ----------------------------------------------------
    def start(self, csv_path: str, seed: int, epochs: int,
              crash_point: Optional[str] = None,
              work_dir: Optional[str] = None,
              on_terminal: Optional[Callable[[], None]] = None) -> dict:
        """Validate input and (re)start training in a background thread.

        ``work_dir`` holds the row-wise label/index staging files; when
        omitted a private temporary directory inside :attr:`data_dir` is
        created and removed once the run terminates or is rejected.  When
        supplied, the caller owns the directory (the web layer passes its
        per-upload directory and removes the whole tree itself).

        ``on_terminal`` fires exactly once when this attempt ends: from the
        worker cleanup after success/training error, or synchronously when
        start is rejected (never after a hard process exit). The web layer
        uses it to delete the per-upload directory.
        """
        try:
            try:
                seed = int(seed)
                epochs = int(epochs)
            except (TypeError, ValueError) as exc:
                raise TrainingError("种子和轮数必须是整数") from exc
            if seed < 0:
                raise TrainingError("随机种子必须是非负整数")
            if epochs <= 0:
                raise TrainingError("训练轮数必须是正整数")
        except TrainingError:
            # No worker will run; release caller cleanup exactly once.
            self._fire_terminal(on_terminal)
            raise

        if work_dir is None:
            staging_dir = tempfile.mkdtemp(prefix=".stage-",
                                           dir=self.data_dir)
            owns_staging = True
        else:
            staging_dir = work_dir
            os.makedirs(staging_dir, exist_ok=True)
            owns_staging = False

        # Whole-file streaming validation + index build happens before any
        # checkpoint is touched, so a rejected upload keeps old progress.
        try:
            dataset = stream_validate_csv(csv_path, staging_dir)
        except Exception:
            if owns_staging:
                shutil.rmtree(staging_dir, ignore_errors=True)
            else:
                remove_staging_files(staging_dir)
            self._fire_terminal(on_terminal)
            raise

        data_hash = dataset.csv_hash

        try:
            with self._lock:
                if self._thread is not None and self._thread.is_alive():
                    raise TrainingError("训练正在进行中，请等待结束后再操作")

                # No live worker in this process: remove private staging
                # directories left by earlier hard-crashed attempts. The
                # current attempt's directory and caller-owned work dirs are
                # always preserved.
                self._sweep_stage_dirs(keep=staging_dir)

                existing = self.load_checkpoint()
                if existing is not None:
                    if existing.finished:
                        raise TrainingError(
                            "训练已完成。如需重新训练，请先重置当前进度。")
                    if existing.csv_hash != data_hash:
                        # Refuse resume but keep the original progress
                        # untouched.
                        raise TrainingError(
                            "CSV 内容与已有检查点不一致，已拒绝续训并保留原进度。"
                            "如确需重新训练，请先重置当前进度。")
                    if existing.seed != seed or existing.epochs != epochs:
                        raise TrainingError(
                            "续训时种子和轮数必须与原训练一致，已保留原进度。")
                    if (existing.n_samples != dataset.n_samples
                            or existing.n_features != dataset.n_features):
                        raise TrainingError(
                            "CSV 维度与已有检查点不一致，已拒绝续训并保留原进度。")
                    state = existing
                    mode = "resume"
                else:
                    state = TrainState.initial(
                        data_hash, seed, epochs,
                        n_samples=dataset.n_samples,
                        n_features=dataset.n_features)
                    self.save_checkpoint(state)
                    mode = "start"

                self._error = None
                self._crash_point = crash_point
                self._run_id = uuid.uuid4().hex
                self._write_status(state, running=True, error=None)
                self._thread = threading.Thread(
                    target=self._run,
                    args=(dataset, state, staging_dir, owns_staging,
                          on_terminal),
                    name="trainer",
                    daemon=True,
                )
                self._thread.start()
        except Exception:
            # Rejected start: never leave this attempt's staging files
            # behind. The existing checkpoint is deliberately untouched.
            dataset.remove_staging_files()
            if owns_staging:
                shutil.rmtree(staging_dir, ignore_errors=True)
            self._fire_terminal(on_terminal)
            raise

        return {"mode": mode, "total_batches_saved":
                state.total_batches_saved}

    @staticmethod
    def _fire_terminal(on_terminal: Optional[Callable[[], None]]) -> None:
        if on_terminal is None:
            return
        try:
            on_terminal()
        except Exception:  # noqa: BLE001 - cleanup must never mask outcome
            pass

    def _sweep_stage_dirs(self, keep: Optional[str] = None) -> None:
        """Remove private ``.stage-*`` dirs left by crashed attempts."""
        keep_real = os.path.abspath(keep) if keep else None
        try:
            for name in os.listdir(self.data_dir):
                if not name.startswith(".stage-"):
                    continue
                path = os.path.join(self.data_dir, name)
                if keep_real is not None and \
                        os.path.abspath(path) == keep_real:
                    continue
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
        except OSError:
            pass

    def reset(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise TrainingError("训练正在进行中，无法重置")
            for path in (self.checkpoint_path, self.status_path):
                if os.path.exists(path):
                    os.unlink(path)
            # Best-effort sweep of staging directories left behind by a
            # hard-crashed direct Trainer run.
            self._sweep_stage_dirs()
            self._error = None
            self._run_id = None

    def status(self) -> Optional[dict]:
        """Return current status, derived from checkpoint + thread state."""
        data = None
        if os.path.exists(self.status_path):
            try:
                with open(self.status_path) as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                data = None

        state = self.load_checkpoint()
        if state is None:
            return None

        with self._lock:
            alive = (self._thread is not None
                     and self._thread.is_alive())
            error = self._error

        # The status file may claim "running" while no worker exists in this
        # process (e.g. after a hard crash and restart). A run_id mismatch
        # proves the file is a stale leftover from a dead process.
        file_claims_running = bool(data and data.get("running"))
        same_run = bool(data and data.get("run_id") == self._run_id)
        if file_claims_running and not (alive and same_run):
            running = False
        else:
            running = alive

        result = {
            "running": running,
            "finished": state.finished,
            "error": error,
            "csv_hash": state.csv_hash,
            "seed": state.seed,
            "epochs": state.epochs,
            "epoch": state.epoch,
            "batch_in_epoch": state.batch,
            "batches_per_epoch": int(np.ceil(state.n_samples / BATCH_SIZE)),
            "total_batches_saved": state.total_batches_saved,
            "n_samples": state.n_samples,
            "n_features": state.n_features,
            "has_weights": state.finished,
        }
        return result

    def weights_bytes(self) -> Optional[bytes]:
        """Serialize final weights/biases for download."""
        state = self.load_checkpoint()
        if state is None or not state.finished:
            return None
        import io
        buf = io.BytesIO()
        # Last row of the augmented matrix is the bias.
        np.savez(buf, weights=state.weights[:-1, :],
                 bias=state.weights[-1, :], seed=np.int64(state.seed),
                 epochs=np.int64(state.epochs), csv_hash=state.csv_hash)
        return buf.getvalue()

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # -- training loop -----------------------------------------------------
    def _run(self, a, b=None, c=None, d=False, e=None) -> None:
        # Normalize both signatures:
        #   new: _run(dataset, state, staging_dir, owns_staging, on_terminal)
        #   old: _run(labels, pixels, state)
        if isinstance(b, TrainState):
            dataset = a
            state = b
            staging_dir = c
            owns_staging = bool(d)
            on_terminal = e
        else:
            labels, pixels, state = a, b, c
            dataset = InMemoryDataset(labels, pixels)
            staging_dir = None
            owns_staging = False
            on_terminal = None
        try:
            rng = np.random.default_rng()
            rng.bit_generator.state = state.rng_state
            n = dataset.n_samples
            batches_per_epoch = int(np.ceil(n / BATCH_SIZE))

            while state.epoch < state.epochs:
                if state.current_perm is None:
                    # Fresh epoch: draw (and immediately persist) the order.
                    perm = rng.permutation(n)
                    state.current_perm = perm
                    state.batch = 0
                    state.rng_state = rng.bit_generator.state
                    self.save_checkpoint(state)
                else:
                    # Mid-epoch resume: reuse the exact order drawn before the
                    # crash. No RNG draw happens here, so the stream stays in
                    # lock-step with an uninterrupted run.
                    perm = state.current_perm

                # Resume inside an epoch: skip already-completed batches.
                start_batch = state.batch
                for b in range(start_batch, batches_per_epoch):
                    lo = b * BATCH_SIZE
                    hi = min(lo + BATCH_SIZE, n)
                    # Seek directly to the samples named by the original
                    # shuffle order; only this batch's pixel buffer exists.
                    batch_x, batch_y = dataset.read_batch(perm[lo:hi])
                    grad = _softmax_cross_entropy_grad(
                        batch_x, batch_y, state.weights)
                    state.velocity = (
                        MOMENTUM * state.velocity
                        - LEARNING_RATE * grad)
                    state.weights = state.weights + state.velocity
                    state.batch = b + 1
                    state.total_batches_saved += 1
                    state.rng_state = rng.bit_generator.state
                    self.save_checkpoint(state)
                    if state.total_batches_saved % 5 == 0:
                        self._write_status(
                            state, running=True, error=None)
                    if self._crash_point == CRASH_AFTER_SAVE:
                        os._exit(7)

                state.epoch += 1
                state.batch = 0
                # Drop the finished epoch's order before the next draw.
                state.current_perm = None
                state.rng_state = rng.bit_generator.state
                self.save_checkpoint(state)
                self._write_status(state, running=True, error=None)

            state.finished = True
            state.rng_state = rng.bit_generator.state
            self.save_checkpoint(state)
            self._write_status(state, running=False, error=None)
        except Exception as exc:  # noqa: BLE001 - surfaced via status
            with self._lock:
                self._error = str(exc)
            try:
                self._write_status(state, running=False, error=str(exc))
            except OSError:
                pass
        finally:
            # Release mappings/file handles and remove this attempt's
            # row-wise staging files, then fire the web upload cleanup hook.
            try:
                dataset.remove_staging_files()
            except Exception:  # noqa: BLE001 - cleanup must not mask outcome
                pass
            if owns_staging:
                shutil.rmtree(staging_dir, ignore_errors=True)
            self._fire_terminal(on_terminal)


# ---------------------------------------------------------------------------
# JSON helpers for numpy RNG state (contains tuples and numpy scalars)
# ---------------------------------------------------------------------------
def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return {"__ndarray__": True,
                "data": obj.tolist(),
                "dtype": str(obj.dtype)}
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _dejsonable(obj):
    if isinstance(obj, dict):
        if obj.get("__ndarray__"):
            return np.array(obj["data"], dtype=np.dtype(obj["dtype"]))
        return {k: _dejsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_dejsonable(v) for v in obj]
    return obj


def _restore_rng_state(obj) -> dict:
    """Rebuild a numpy bit-generator state dict from JSON data.

    JSON turns tuples into lists; numpy requires the inner ``state`` entry
    to keep its original type (scalar int for PCG64, tuple for Philox/SFC64)
    and the surrounding fields to be plain Python ints.
    """
    restored = _dejsonable(obj)
    bit = restored["state"]
    if isinstance(bit["state"], list):
        bit["state"] = tuple(int(x) for x in bit["state"])
    else:
        bit["state"] = int(bit["state"])
    bit["inc"] = int(bit["inc"])
    restored["has_uint32"] = int(restored["has_uint32"])
    restored["uinteger"] = int(restored["uinteger"])
    return restored
