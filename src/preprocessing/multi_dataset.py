"""Reusable dataset-specific preprocessing for LogHub datasets (HDFS, BGL, OpenStack, Hadoop).

Each dataset is parsed into isolated session/window records preserving
chronological timestamps, raw templates, and labels without sharing event IDs
across datasets or leaking test vocabulary into training.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.detection.hybrid_evaluation import (
    DEFAULT_LABELS_PATH,
    DEFAULT_MATRIX_PATH,
    DEFAULT_TEMPLATES_PATH,
    _binary_labels,
    load_hdfs_event_data,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Generic template sanitization regexes (order matters)
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_REQ_RE = re.compile(r"\breq-[0-9a-fA-F-]+\b")
_BLK_RE = re.compile(r"blk_-?\d+")
_IP_PORT_RE = re.compile(r"/?\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?")
_HEX_RE = re.compile(r"\b0x[0-9a-fA-F]+\b")
_PATH_RE = re.compile(r"(?:/[\w.\-]+)+")
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_WS_RE = re.compile(r"\s+")

_OS_TS_RE = re.compile(r"^(\S+)\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}\.\d+)\s+\d+\s+(\w+)\s+(\S+)\s+\[(.*?)\]\s*(.*)$")
_OS_INSTANCE_RE = re.compile(r"(?:instance:\s*|/servers/)([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})")
_HD_TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2},\d{3})\s+(\w+)\s+\[([^\]]+)\]\s+([^:]+):\s*(.*)$")


def sanitize_message_to_template(message: str) -> str:
    """Replace volatile parameters (UUIDs, IPs, paths, hex, numbers) with placeholders."""
    text = str(message)
    text = _UUID_RE.sub("<UUID>", text)
    text = _REQ_RE.sub("<REQ>", text)
    text = _BLK_RE.sub("<BLOCK>", text)
    text = _IP_PORT_RE.sub("<IP>", text)
    text = _HEX_RE.sub("<HEX>", text)
    text = _PATH_RE.sub("<PATH>", text)
    text = _NUM_RE.sub("<NUM>", text)
    return _WS_RE.sub(" ", text).strip()


@dataclass
class DatasetSessionData:
    """Dataset-isolated session/window representation for chronological or split evaluation."""

    dataset_name: str
    session_ids: List[str]
    timestamps: List[float]  # Unix epoch seconds (or 0.0 if unavailable)
    has_timestamps: bool
    labels: np.ndarray  # int8 (0 normal, 1 anomaly)
    template_sequences: List[List[str]]  # per-session list of sanitized templates
    raw_audit: Dict[str, object]


def build_count_matrix_from_fit_vocab(
    sequences: Sequence[Sequence[str]],
    vocab_templates: Sequence[str],
) -> np.ndarray:
    """Build log1p event-count matrix using ONLY templates from the fit vocabulary."""
    tpl_to_idx = {tpl: i for i, tpl in enumerate(vocab_templates)}
    mat = np.zeros((len(sequences), len(vocab_templates)), dtype=np.float64)
    for row_idx, seq in enumerate(sequences):
        for tpl in seq:
            col = tpl_to_idx.get(tpl)
            if col is not None:
                mat[row_idx, col] += 1.0
    return np.log1p(mat)


def load_bgl_sessions(
    log_path: Path = PROJECT_ROOT / "data" / "raw" / "BGL" / "BGL.log",
    *,
    window_seconds: int = 300,
    max_records: Optional[int] = None,
) -> DatasetSessionData:
    """Parse BGL.log into chronological fixed-time windows (default 5 min = 300s).

    Preserves exact line ordering and timestamps. A window is labeled anomalous (1)
    if at least one alert line (column 0 != '-') occurs within it.
    """
    if not log_path.is_file():
        raise FileNotFoundError(f"BGL.log not found at {log_path}")

    total_lines = 0
    malformed = 0
    normal_lines = 0
    anomaly_lines = 0
    min_ts: Optional[float] = None
    max_ts: Optional[float] = None
    unique_templates = set()

    windows: Dict[int, Dict[str, object]] = {}
    ordered_keys: List[int] = []

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if max_records is not None and total_lines >= max_records:
                break
            line = line.rstrip("\r\n")
            if not line:
                continue
            total_lines += 1
            parts = line.split(None, 9)
            if len(parts) < 10:
                malformed += 1
                continue
            tag, epoch_str = parts[0], parts[1]
            try:
                ts = float(epoch_str)
            except ValueError:
                malformed += 1
                continue

            is_anom = 0 if tag == "-" else 1
            if is_anom:
                anomaly_lines += 1
            else:
                normal_lines += 1

            if min_ts is None or ts < min_ts:
                min_ts = ts
            if max_ts is None or ts > max_ts:
                max_ts = ts

            comp_level = f"{parts[7]}:{parts[8]}"
            tpl = f"{comp_level} {sanitize_message_to_template(parts[9])}"
            unique_templates.add(tpl)

            win_id = int(ts // window_seconds)
            if win_id not in windows:
                windows[win_id] = {"ts": ts, "label": 0, "templates": []}
                ordered_keys.append(win_id)
            if is_anom:
                windows[win_id]["label"] = 1
            windows[win_id]["templates"].append(tpl)

    ordered_keys.sort()
    session_ids = [f"bgl_win_{k}" for k in ordered_keys]
    timestamps = [float(windows[k]["ts"]) for k in ordered_keys]
    labels = np.asarray([int(windows[k]["label"]) for k in ordered_keys], dtype=np.int8)
    seqs = [list(windows[k]["templates"]) for k in ordered_keys]

    return DatasetSessionData(
        dataset_name="BGL",
        session_ids=session_ids,
        timestamps=timestamps,
        has_timestamps=True,
        labels=labels,
        template_sequences=seqs,
        raw_audit={
            "total_lines": total_lines,
            "malformed_lines": malformed,
            "normal_lines": normal_lines,
            "anomaly_lines": anomaly_lines,
            "unique_templates": len(unique_templates),
            "window_seconds": window_seconds,
            "num_sessions": len(session_ids),
            "normal_sessions": int(np.sum(labels == 0)),
            "anomaly_sessions": int(np.sum(labels == 1)),
            "min_timestamp": min_ts,
            "max_timestamp": max_ts,
        },
    )


def load_openstack_sessions(
    raw_dir: Path = PROJECT_ROOT / "data" / "raw" / "OpenStack",
    *,
    window_seconds: int = 60,
) -> DatasetSessionData:
    """Parse OpenStack normal1, normal2, and abnormal logs into chronological windows.

    Preserves VM-instance anomaly labels from anomaly_labels.txt: any window in
    openstack_abnormal.log containing an anomalous VM UUID (or lines from
    openstack_abnormal.log when grouped by VM/window) is labeled accurately.
    """
    lbl_path = raw_dir / "anomaly_labels.txt"
    if not lbl_path.is_file():
        raise FileNotFoundError(f"OpenStack anomaly_labels.txt not found at {lbl_path}")

    anom_uuids = set()
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = _UUID_RE.search(line)
        if m:
            anom_uuids.add(m.group(0).lower())

    files = [
        ("normal1", raw_dir / "openstack_normal1.log", False),
        ("normal2", raw_dir / "openstack_normal2.log", False),
        ("abnormal", raw_dir / "openstack_abnormal.log", True),
    ]

    total_lines = 0
    malformed = 0
    unique_templates = set()
    min_ts: Optional[float] = None
    max_ts: Optional[float] = None

    from datetime import datetime

    sessions: List[Tuple[float, str, int, List[str]]] = []

    for tag, fpath, is_abn_file in files:
        if not fpath.is_file():
            continue
        win_map: Dict[int, Dict[str, object]] = {}
        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                total_lines += 1
                m = _OS_TS_RE.match(line)
                if not m:
                    malformed += 1
                    continue
                _, ts_str, level, comp, _, msg = m.groups()
                try:
                    ts = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S.%f").timestamp()
                except ValueError:
                    malformed += 1
                    continue

                if min_ts is None or ts < min_ts:
                    min_ts = ts
                if max_ts is None or ts > max_ts:
                    max_ts = ts

                tpl = f"{comp}:{level} {sanitize_message_to_template(msg)}"
                unique_templates.add(tpl)

                has_anom_uuid = False
                if is_abn_file:
                    for u in _UUID_RE.findall(line):
                        if u.lower() in anom_uuids:
                            has_anom_uuid = True
                            break

                win_id = int(ts // window_seconds)
                if win_id not in win_map:
                    win_map[win_id] = {"ts": ts, "label": 0, "templates": []}
                if has_anom_uuid:
                    win_map[win_id]["label"] = 1
                win_map[win_id]["templates"].append(tpl)

        for wk in sorted(win_map.keys()):
            entry = win_map[wk]
            sessions.append((float(entry["ts"]), f"os_{tag}_{wk}", int(entry["label"]), list(entry["templates"])))

    # Sort all windows chronologically by timestamp
    sessions.sort(key=lambda x: x[0])
    timestamps = [s[0] for s in sessions]
    session_ids = [s[1] for s in sessions]
    labels = np.asarray([s[2] for s in sessions], dtype=np.int8)
    seqs = [s[3] for s in sessions]

    return DatasetSessionData(
        dataset_name="OpenStack",
        session_ids=session_ids,
        timestamps=timestamps,
        has_timestamps=True,
        labels=labels,
        template_sequences=seqs,
        raw_audit={
            "total_lines": total_lines,
            "malformed_lines": malformed,
            "unique_templates": len(unique_templates),
            "anomalous_vm_uuids": len(anom_uuids),
            "window_seconds": window_seconds,
            "num_sessions": len(session_ids),
            "normal_sessions": int(np.sum(labels == 0)),
            "anomaly_sessions": int(np.sum(labels == 1)),
            "min_timestamp": min_ts,
            "max_timestamp": max_ts,
        },
    )


def load_hadoop_sessions(
    raw_dir: Path = PROJECT_ROOT / "data" / "raw" / "Hadoop",
) -> DatasetSessionData:
    """Parse Hadoop application_* folders using abnormal_label.txt into per-container sessions.

    Each container log belongs to a single application_id; labels are inherited from
    abnormal_label.txt (Normal=0, Machine down / Network disconnection / Disk full=1).
    We also preserve application_id prefix in session_id so splits can group by application
    or run chronologically across applications without leaking containers from the same app.
    """
    lbl_path = raw_dir / "abnormal_label.txt"
    if not lbl_path.is_file():
        raise FileNotFoundError(f"Hadoop abnormal_label.txt not found at {lbl_path}")

    app_labels: Dict[str, int] = {}
    current_is_normal = True
    for raw_line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if line.startswith("Normal:"):
            current_is_normal = True
        elif any(line.startswith(k) for k in ("Machine down:", "Network disconnection:", "Disk full:")):
            current_is_normal = False
        elif line.startswith("+ application_"):
            app_id = line.split("+ ", 1)[1].strip()
            app_labels[app_id] = 0 if current_is_normal else 1

    from datetime import datetime

    total_lines = 0
    malformed = 0
    unique_templates = set()
    min_ts: Optional[float] = None
    max_ts: Optional[float] = None
    sessions: List[Tuple[float, str, int, List[str]]] = []

    for app_id, lbl in sorted(app_labels.items()):
        app_dir = raw_dir / app_id
        if not app_dir.is_dir():
            continue
        for log_file in sorted(app_dir.glob("*.log")):
            tpls: List[str] = []
            first_ts: Optional[float] = None
            with open(log_file, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    total_lines += 1
                    m = _HD_TS_RE.match(line)
                    if not m:
                        malformed += 1
                        continue
                    ts_str, level, _, comp, msg = m.groups()
                    try:
                        ts = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S,%f").timestamp()
                    except ValueError:
                        malformed += 1
                        continue
                    if first_ts is None:
                        first_ts = ts
                    if min_ts is None or ts < min_ts:
                        min_ts = ts
                    if max_ts is None or ts > max_ts:
                        max_ts = ts
                    tpl = f"{comp}:{level} {sanitize_message_to_template(msg)}"
                    unique_templates.add(tpl)
                    tpls.append(tpl)
            if tpls and first_ts is not None:
                sessions.append((first_ts, f"{app_id}__{log_file.stem}", lbl, tpls))

    sessions.sort(key=lambda x: x[0])
    timestamps = [s[0] for s in sessions]
    session_ids = [s[1] for s in sessions]
    labels = np.asarray([s[2] for s in sessions], dtype=np.int8)
    seqs = [s[3] for s in sessions]

    return DatasetSessionData(
        dataset_name="Hadoop",
        session_ids=session_ids,
        timestamps=timestamps,
        has_timestamps=True,
        labels=labels,
        template_sequences=seqs,
        raw_audit={
            "total_lines": total_lines,
            "malformed_lines": malformed,
            "unique_templates": len(unique_templates),
            "num_applications": len(app_labels),
            "num_sessions": len(session_ids),
            "normal_sessions": int(np.sum(labels == 0)),
            "anomaly_sessions": int(np.sum(labels == 1)),
            "min_timestamp": min_ts,
            "max_timestamp": max_ts,
        },
    )


def load_hdfs_audit() -> Dict[str, object]:
    """Return audit summary for existing HDFS_v1 preprocessed dataset."""
    data = load_hdfs_event_data(DEFAULT_MATRIX_PATH, DEFAULT_LABELS_PATH, DEFAULT_TEMPLATES_PATH)
    y = _binary_labels(data.labels.loc[data.counts.index].tolist(), partition_name="audit")
    return {
        "num_sessions": len(data.counts),
        "normal_sessions": int(np.sum(y == 0)),
        "anomaly_sessions": int(np.sum(y == 1)),
        "unique_templates": len(data.event_columns),
        "has_timestamps": False,
    }
