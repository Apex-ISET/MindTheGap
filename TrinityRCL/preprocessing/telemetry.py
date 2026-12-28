from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from trinityrcl.utils import (
    bucket_count,
    bucket_values,
    cort,
    detect_score,
    dwt,
    ensure_parent,
    log_level,
    normalize_log_template,
    normalize_service,
    parse_time,
    split_host_service,
    status_is_failure,
)


ALL_MODALITIES = ("T", "M", "L")


def normalize_anomaly_type(value: object) -> str:
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    return text or "unknown"


@dataclass
class TelemetryDataset:
    name: str
    ytrues: list[str]
    yentrys: list[str]
    data: list[dict[str, Any]]
    case_ids: list[str]
    case_metas: list[dict[str, Any]]

    def __len__(self) -> int:
        return len(self.data)

    def __iter__(self):
        for idx, item in enumerate(self.data):
            yield self.ytrues[idx], self.yentrys[idx], item

    def save(self, path: Path) -> None:
        ensure_parent(path)
        payload = {
            "name": self.name,
            "ytrues": self.ytrues,
            "yentrys": self.yentrys,
            "case_ids": self.case_ids,
            "case_metas": self.case_metas,
            "data": self.data,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TelemetryDataset":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            name=payload["name"],
            ytrues=payload["ytrues"],
            yentrys=payload["yentrys"],
            case_ids=payload.get("case_ids", [str(i) for i in range(len(payload["data"]))]),
            case_metas=payload.get("case_metas", [{} for _ in range(len(payload["data"]))]),
            data=payload["data"],
        )


class NewDatasetAdapter:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.dataset = str(config["dataset"])
        self.dataset_dir = Path(config["dataset_dir"]).expanduser().resolve()
        self.modality = str(config.get("modality", config.get("ablation", "TML"))).upper()
        self.itv = int(config.get("itv", 60))
        self.case_window_minutes = int(config.get("case_window_minutes", 30))
        self.reference_window_minutes = int(config.get("reference_window_minutes", 60))
        self.groundtruth_time_offset_seconds = float(config.get("groundtruth_time_offset_hours", 0)) * 3600.0
        self.metric_files = list(config.get("metric_files", []))
        self.service_metric_keywords = list(config.get("service_metric_keywords", []))
        self.max_fault_events_per_host = int(config.get("max_fault_events_per_host", 30))
        self.start_date = config.get("start_date")
        self.max_cases = config.get("max_cases")
        self.seed = int(config.get("seed", 2024))
        self.read_chunksize = int(config.get("read_chunksize", config.get("stats_chunksize", 200_000)))
        self.store_raw_series = bool(config.get("store_raw_series", True))

    def load(self) -> TelemetryDataset:
        ytrues: list[str] = []
        yentrys: list[str] = []
        data: list[dict[str, Any]] = []
        case_ids: list[str] = []
        case_metas: list[dict[str, Any]] = []
        rng = np.random.default_rng(self.seed)

        days = self._iter_days()
        total_cases = 0
        for day_dir in days:
            gt_path = day_dir / "groundtruth.csv"
            if not gt_path.exists():
                continue
            groundtruth = pd.read_csv(gt_path)
            if groundtruth.empty:
                continue
            frame_groundtruth = groundtruth
            if self.max_cases:
                remaining = int(self.max_cases) - total_cases
                frame_groundtruth = groundtruth.head(max(remaining, 1))
            frames = self._load_day_frames(day_dir, frame_groundtruth)
            iterator = tqdm(groundtruth.iterrows(), total=len(groundtruth), desc=f"{self.dataset} {day_dir.name}")
            for row_idx, case in iterator:
                case_data = self._build_case(day_dir.name, row_idx, case, frames, rng)
                if case_data is None:
                    continue
                ytrues.append(case_data["ytrue"])
                yentrys.append(case_data["yentry"])
                case_ids.append(case_data["case_id"])
                case_metas.append(case_data["case_meta"])
                data.append(case_data["data"])
                total_cases += 1
                if self.max_cases and total_cases >= int(self.max_cases):
                    return TelemetryDataset(self.dataset, ytrues, yentrys, data, case_ids, case_metas)

        return TelemetryDataset(self.dataset, ytrues, yentrys, data, case_ids, case_metas)

    def _iter_days(self) -> list[Path]:
        days = [p for p in sorted(self.dataset_dir.iterdir()) if p.is_dir()]
        if self.start_date:
            days = [p for p in days if p.name >= str(self.start_date)]
        return days

    def _load_day_frames(self, day_dir: Path, groundtruth: pd.DataFrame) -> dict[str, pd.DataFrame]:
        time_bounds = self._time_bounds(groundtruth)
        log_path = day_dir / "log" / "log.csv"
        trace_path = day_dir / "trace" / "trace.csv"
        logs = (
            self._read_csv_window(log_path, ["timestamp", "service", "message"], time_bounds)
            if "L" in self.modality and log_path.exists()
            else pd.DataFrame()
        )
        traces = (
            self._read_csv_window(
                trace_path,
                ["timestamp", "service_name", "trace_id", "span_id", "parent_id", "st_time", "ed_time", "status_code"],
                time_bounds,
            )
            if "T" in self.modality and trace_path.exists()
            else pd.DataFrame()
        )
        metrics = self._read_metrics(day_dir / "metric", time_bounds) if "M" in self.modality else pd.DataFrame()

        for frame in (logs, traces, metrics):
            if "timestamp" in frame.columns:
                frame["timestamp"] = pd.to_numeric(frame["timestamp"], errors="coerce")
                frame.dropna(subset=["timestamp"], inplace=True)
                frame.sort_values("timestamp", inplace=True, kind="mergesort")
                frame.reset_index(drop=True, inplace=True)

        if not logs.empty:
            logs["service_norm"] = logs["service"].apply(lambda v: normalize_service(self.dataset, v))
            logs["event_id"] = logs["message"].apply(normalize_log_template)
            logs["level_norm"] = logs["message"].apply(log_level)
        if not traces.empty:
            traces["service_norm"] = traces["service_name"].apply(lambda v: normalize_service(self.dataset, v))
            traces["duration"] = pd.to_numeric(traces["ed_time"], errors="coerce") - pd.to_numeric(traces["st_time"], errors="coerce")
            traces["failed"] = traces["status_code"].apply(status_is_failure)
        if not metrics.empty:
            metrics[["host_norm", "service_norm"]] = metrics["cmdb_id"].apply(
                lambda v: pd.Series(split_host_service(self.dataset, v))
            )
        return {"logs": logs, "traces": traces, "metrics": metrics}

    def _time_bounds(self, groundtruth: pd.DataFrame) -> tuple[float, float] | None:
        starts: list[float] = []
        ends: list[float] = []
        for _, case in groundtruth.iterrows():
            raw_ed_time = parse_time(case.get("ed_time") or case.get("st_time"))
            if raw_ed_time == 0:
                continue
            ed_time = raw_ed_time + self.groundtruth_time_offset_seconds
            starts.append(ed_time - self.reference_window_minutes * 60)
            ends.append(ed_time)
        if not starts:
            return None
        return min(starts), max(ends)

    def _read_csv_window(self, path: Path, usecols: list[str], time_bounds: tuple[float, float] | None) -> pd.DataFrame:
        frames = []
        for frame in pd.read_csv(path, usecols=usecols, chunksize=self.read_chunksize):
            if "timestamp" in frame.columns:
                frame["timestamp"] = pd.to_numeric(frame["timestamp"], errors="coerce")
                if time_bounds:
                    frame = frame[(frame["timestamp"] >= time_bounds[0]) & (frame["timestamp"] <= time_bounds[1])]
            if not frame.empty:
                frames.append(frame)
        if not frames:
            return pd.DataFrame(columns=usecols)
        return pd.concat(frames, ignore_index=True)

    def _read_metrics(self, metric_dir: Path, time_bounds: tuple[float, float] | None) -> pd.DataFrame:
        if not metric_dir.exists():
            return pd.DataFrame()
        if self.metric_files:
            paths = [metric_dir / name for name in self.metric_files]
        else:
            paths = sorted(metric_dir.glob("*.csv*"))
        frames = []
        for path in paths:
            if path.exists():
                frames.append(self._read_csv_window(path, ["timestamp", "cmdb_id", "kpi_name", "value"], time_bounds))
        if not frames:
            return pd.DataFrame()
        return pd.concat([frame for frame in frames if not frame.empty], ignore_index=True) if any(not frame.empty for frame in frames) else pd.DataFrame()

    def _build_case(
        self,
        day_name: str,
        row_idx: int,
        case: pd.Series,
        frames: dict[str, pd.DataFrame],
        rng: np.random.Generator,
    ) -> dict[str, Any] | None:
        ytrue = normalize_service(self.dataset, case.get("service", ""))
        raw_ed_time = parse_time(case.get("ed_time") or case.get("st_time"))
        ed_time = raw_ed_time + self.groundtruth_time_offset_seconds
        anomaly_type = normalize_anomaly_type(case.get("anomaly_type", "unknown"))
        case_meta = {
            "date": str(case.get("date", day_name)),
            "day": day_name,
            "row": int(row_idx),
            "service": str(case.get("service", "")),
            "instance": str(case.get("instance", "")),
            "anomaly_type": anomaly_type,
            "st_time_raw": str(case.get("st_time", "")),
            "ed_time_raw": str(case.get("ed_time", "")),
            "modality": self.modality,
        }
        if raw_ed_time == 0:
            return self._empty_case(day_name, row_idx, ytrue, case_meta)
        st_time = ed_time - self.case_window_minutes * 60
        pre_st_time = ed_time - self.reference_window_minutes * 60
        case_meta["st_time"] = st_time
        case_meta["ed_time"] = ed_time

        logs = self._window(frames["logs"], st_time, ed_time)
        traces = self._window(frames["traces"], pre_st_time, ed_time)
        metrics = self._window(frames["metrics"], pre_st_time, ed_time)

        enabled_metrics = metrics if "M" in self.modality else metrics.iloc[0:0].copy()
        enabled_logs = logs if "L" in self.modality else logs.iloc[0:0].copy()
        enabled_traces = traces if "T" in self.modality else traces.iloc[0:0].copy()

        deploy = self._build_deploy(enabled_metrics, enabled_logs, enabled_traces)
        trace, trace_series, trace_scores = self._build_trace(enabled_traces, st_time, ed_time, pre_st_time)
        fault, log_series, log_scores = self._build_fault(enabled_logs, st_time, ed_time, deploy)
        hmetric, smetric, metric_scores = self._build_metrics(enabled_metrics, st_time, ed_time)

        candidates = self._select_candidates(trace_scores, metric_scores, log_scores)
        if not candidates:
            return self._empty_case(day_name, row_idx, ytrue, case_meta)
        max_score = max(candidates.values())
        best = sorted([svc for svc, score in candidates.items() if score == max_score])
        yentry = str(rng.choice(best)) if len(best) > 1 else best[0]

        entry_series = self._choose_entry_series(yentry, smetric, log_series, trace_series)
        metric_edge_scores = self._metric_edge_scores(hmetric, entry_series)
        fault_edge_scores = self._fault_edge_scores(fault, entry_series)
        hmetric_payload = hmetric if self.store_raw_series else metric_edge_scores
        fault_payload = fault if self.store_raw_series else fault_edge_scores
        data = {
            "fault": self._mask_dict(fault_payload, "L"),
            "hmetric": self._mask_dict(hmetric_payload, "M"),
            "smetric": self._mask_dict(smetric, "M"),
            "trace": self._mask_dict(trace, "T"),
            "deploy": deploy,
            "entry_series": entry_series,
            "metric_edge_scores": self._mask_dict(metric_edge_scores, "M"),
            "fault_edge_scores": self._mask_dict(fault_edge_scores, "L"),
            "candidate_scores": {
                "trace": trace_scores,
                "metric": metric_scores,
                "log": log_scores,
                "selected": candidates,
            },
            "case_meta": {
                **case_meta,
                "st_time": st_time,
                "ed_time": ed_time,
                "modality": self.modality,
            },
        }
        return {
            "case_id": f"{day_name}-{row_idx}",
            "ytrue": ytrue,
            "yentry": yentry,
            "data": data,
            "case_meta": data["case_meta"],
        }

    def _empty_case(self, day_name: str, row_idx: int, ytrue: str, case_meta: dict[str, Any]) -> dict[str, Any]:
        data = {
            "fault": {},
            "hmetric": {},
            "smetric": {},
            "trace": {},
            "deploy": {},
            "entry_series": [0.0] * max(1, self.case_window_minutes * 60 // self.itv),
            "candidate_scores": {"trace": {}, "metric": {}, "log": {}, "selected": {}},
            "case_meta": case_meta,
        }
        return {
            "case_id": f"{day_name}-{row_idx}",
            "ytrue": ytrue,
            "yentry": "",
            "data": data,
            "case_meta": case_meta,
        }

    @staticmethod
    def _window(df: pd.DataFrame, st_time: float, ed_time: float) -> pd.DataFrame:
        if df.empty or "timestamp" not in df.columns:
            return df.iloc[0:0].copy()
        timestamps = df["timestamp"].to_numpy(dtype=float, copy=False)
        left = int(np.searchsorted(timestamps, st_time, side="left"))
        right = int(np.searchsorted(timestamps, ed_time, side="right"))
        return df.iloc[left:right].copy()

    def _build_deploy(self, metrics: pd.DataFrame, logs: pd.DataFrame, traces: pd.DataFrame) -> dict[str, str]:
        deploy: dict[str, str] = {}
        if not metrics.empty:
            for _, row in metrics[["service_norm", "host_norm"]].dropna().drop_duplicates().iterrows():
                service = str(row["service_norm"])
                host = str(row["host_norm"])
                if service:
                    deploy.setdefault(service, host)
        for df, column in ((logs, "service_norm"), (traces, "service_norm")):
            if not df.empty and column in df.columns:
                for service in sorted(set(df[column].dropna().astype(str))):
                    if service:
                        deploy.setdefault(service, service)
        return deploy

    def _build_trace(
        self,
        traces: pd.DataFrame,
        st_time: float,
        ed_time: float,
        pre_st_time: float,
    ) -> tuple[dict[str, dict[str, float]], dict[str, list[float]], dict[str, float]]:
        if traces.empty:
            return {}, {}, {}
        span_map = traces[["span_id", "service_norm"]].dropna().drop_duplicates().rename(
            columns={"span_id": "parent_id", "service_norm": "parent_service"}
        )
        merged = pd.merge(traces, span_map, on="parent_id", how="left")
        curr = merged[(merged["timestamp"] >= st_time) & (merged["timestamp"] <= ed_time)].copy()
        if curr.empty:
            return {}, {}, {}

        trace: dict[str, dict[str, float]] = {}
        service_series: dict[str, list[float]] = {}
        service_scores: dict[str, float] = {}
        for service, group in curr.groupby("service_norm"):
            if not service:
                continue
            abnormal = group[group["failed"] | (group["duration"] > group["duration"].median() + 3 * max(group["duration"].std(), 1e-5))]
            series = bucket_count(abnormal, st_time, ed_time, self.itv)
            score = max(float(len(abnormal)) / max(len(group), 1), detect_score(series))
            service_series[str(service)] = series
            if score > 0:
                service_scores[str(service)] = score

        for parent, parent_group in curr.dropna(subset=["parent_service"]).groupby("parent_service"):
            parent = str(parent)
            trace.setdefault(parent, {})
            for child, child_group in parent_group.groupby("service_norm"):
                child = str(child)
                if parent == child or not child:
                    continue
                failures = child_group["failed"].sum()
                if failures == 0:
                    failures = (child_group["duration"] > child_group["duration"].median() + 3 * max(child_group["duration"].std(), 1e-5)).sum()
                score = float(failures) / max(len(child_group), 1)
                if score > 0:
                    trace[parent][child] = score
        return trace, service_series, service_scores

    def _build_fault(
        self,
        logs: pd.DataFrame,
        st_time: float,
        ed_time: float,
        deploy: dict[str, str],
    ) -> tuple[dict[str, dict[str, list[float]]], dict[str, list[float]], dict[str, float]]:
        if logs.empty:
            return {}, {}, {}
        selected = logs[logs["level_norm"].isin(["warning", "error"])].copy()
        if selected.empty:
            selected = logs.copy()
        selected["host_norm"] = selected["service_norm"].map(deploy).fillna(selected["service_norm"])
        fault: dict[str, dict[str, list[float]]] = {}
        service_series: dict[str, list[float]] = {}
        scores: dict[str, float] = {}
        for service, group in selected.groupby("service_norm"):
            series = bucket_count(group, st_time, ed_time, self.itv)
            service_series[str(service)] = series
            score = detect_score(series)
            if score > 0 or sum(series) > 0:
                scores[str(service)] = max(score, sum(series) / max(len(series), 1))
        for host, host_group in selected.groupby("host_norm"):
            host_key = str(host)
            fault.setdefault(host_key, {})
            event_ids = host_group["event_id"].value_counts().head(self.max_fault_events_per_host).index
            filtered = host_group[host_group["event_id"].isin(event_ids)]
            for event_id, event_group in filtered.groupby("event_id"):
                fault[host_key][str(event_id)] = bucket_count(event_group, st_time, ed_time, self.itv)
        return fault, service_series, scores

    def _build_metrics(
        self,
        metrics: pd.DataFrame,
        st_time: float,
        ed_time: float,
    ) -> tuple[dict[str, dict[str, list[float]]], dict[str, list[float]], dict[str, float]]:
        if metrics.empty:
            return {}, {}, {}
        curr = metrics[(metrics["timestamp"] >= st_time) & (metrics["timestamp"] <= ed_time)].copy()
        if curr.empty:
            return {}, {}, {}
        hmetric: dict[str, dict[str, list[float]]] = {}
        service_metric_pool: dict[str, list[list[float]]] = {}
        scores: dict[str, float] = {}
        for (host, kpi), group in curr.groupby(["host_norm", "kpi_name"]):
            series = bucket_values(group, st_time, ed_time, self.itv)
            hmetric.setdefault(str(host), {})[str(kpi)] = series
        for (service, kpi), group in curr.groupby(["service_norm", "kpi_name"]):
            series = bucket_values(group, st_time, ed_time, self.itv)
            service_metric_pool.setdefault(str(service), []).append(series)
            if self._is_service_metric(str(kpi)):
                score = detect_score(series)
                if score > 0:
                    scores[str(service)] = max(scores.get(str(service), 0.0), score)
        smetric: dict[str, list[float]] = {}
        for service, series_list in service_metric_pool.items():
            arr = np.array(series_list, dtype=float)
            smetric[service] = [float(v) for v in arr.mean(axis=0).tolist()]
            scores.setdefault(service, detect_score(smetric[service]))
        return hmetric, smetric, {k: v for k, v in scores.items() if v > 0}

    def _is_service_metric(self, kpi: str) -> bool:
        if not self.service_metric_keywords:
            return True
        return any(keyword in kpi for keyword in self.service_metric_keywords)

    def _select_candidates(
        self,
        trace_scores: dict[str, float],
        metric_scores: dict[str, float],
        log_scores: dict[str, float],
    ) -> dict[str, float]:
        selected: dict[str, float] = {}
        for modality, scores in (("T", trace_scores), ("M", metric_scores), ("L", log_scores)):
            if modality not in self.modality:
                continue
            for service, score in scores.items():
                selected[service] = selected.get(service, 0.0) + float(score)
        return selected

    def _mask_dict(self, payload: dict[str, Any], modality: str) -> dict[str, Any]:
        if modality in self.modality:
            return payload
        return {}

    def _choose_entry_series(
        self,
        yentry: str,
        smetric: dict[str, list[float]],
        log_series: dict[str, list[float]],
        trace_series: dict[str, list[float]],
    ) -> list[float]:
        for modality, source in (("M", smetric), ("L", log_series), ("T", trace_series)):
            if modality in self.modality and yentry in source:
                return source[yentry]
        slots = self.case_window_minutes * 60 // self.itv
        return [0.0] * max(1, slots)

    @staticmethod
    def _metric_edge_scores(hmetric: dict[str, dict[str, list[float]]], entry_series: list[float]) -> dict[str, dict[str, float]]:
        return {
            host: {kpi: dwt(entry_series, series) for kpi, series in metrics.items()}
            for host, metrics in hmetric.items()
        }

    @staticmethod
    def _fault_edge_scores(fault: dict[str, dict[str, list[float]]], entry_series: list[float]) -> dict[str, dict[str, float]]:
        return {
            host: {event_id: cort(entry_series, series) for event_id, series in faults.items()}
            for host, faults in fault.items()
        }
