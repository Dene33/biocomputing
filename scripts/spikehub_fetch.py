from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://spikehub.finalspark.com"
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "outputs/public_data/raw/finalspark/spikehub"
PRICE_PER_DAY_USD = 10
NS_PER_S = 10**9
NS_PER_DAY = 86400 * NS_PER_S
UA = "biocompute-spikehub-fetch/1.0"
TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:\d{2})$")
API_MAX_WINDOW_S = {
    "spike-count": 86400,
    "spike-events": 300,
    "raw-spikes": 5,
    "stimparams": 3600,
    "triggers": 3600,
    "uv-triggers": 3600,
    "door": 86400,
    "temperature": 86400,
    "co2": 86400,
}
CHANNEL_ENDPOINTS = {"spike-count", "spike-events", "raw-spikes"}
LAB_ENDPOINTS = {"door", "temperature", "co2"}
EXP_DATA_ENDPOINTS = {"spike-count", "spike-events", "raw-spikes", "stimparams", "triggers", "uv-triggers"}


class SpikeHubError(RuntimeError):
    def __init__(self, status: int, code: str, message: str, details: dict | None = None):
        super().__init__(f"HTTP {status} ({code}): {message}")
        self.status = status
        self.code = code
        self.message = message
        self.details = details or {}


def parse_ns(ts: str) -> int:
    m = TS_RE.match(ts.strip())
    if not m:
        raise ValueError(f"Unsupported RFC3339 timestamp: {ts!r}")
    base_s, frac, tz = m.groups()
    dt = datetime.fromisoformat(base_s + ("+00:00" if tz == "Z" else tz)).astimezone(timezone.utc)
    frac_ns = int((frac or "").ljust(9, "0")[:9])
    return int(dt.timestamp()) * NS_PER_S + frac_ns


def format_ns(ns: int) -> str:
    sec, rem = divmod(ns, NS_PER_S)
    dt = datetime.fromtimestamp(sec, tz=timezone.utc)
    if rem == 0:
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + f".{rem:09d}Z"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_atomic(path: Path, data: bytes) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return {"bytes": len(data), "sha256": sha256_bytes(data)}


def load_api_key(args: argparse.Namespace) -> str:
    if getattr(args, "api_key", None):
        return args.api_key.strip()
    if getattr(args, "api_key_file", None):
        for line in Path(args.api_key_file).read_text().splitlines():
            if line.strip():
                return line.strip()
        raise SystemExit(f"No key found in {args.api_key_file}")
    env = os.environ.get("FINALSPARK_API_KEY", "").strip()
    if env:
        return env
    raise SystemExit("Provide API key via FINALSPARK_API_KEY, --api-key-file, or --api-key.")


def _parse_error(status: int, raw: bytes) -> SpikeHubError:
    try:
        body = json.loads(raw.decode("utf-8", errors="replace"))
    except Exception:
        body = {}
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        return SpikeHubError(
            status,
            str(err.get("code") or f"http_{status}"),
            str(err.get("message") or raw[:200].decode("utf-8", errors="replace")),
            err.get("details") if isinstance(err.get("details"), dict) else {},
        )
    return SpikeHubError(status, f"http_{status}", raw[:200].decode("utf-8", errors="replace"), {})


class SpikeHubClient:
    def __init__(self, base: str = BASE, opener: urllib.request.OpenerDirector | None = None,
                 sleep_fn=time.sleep):
        self.base = base.rstrip("/")
        self.opener = opener or urllib.request.build_opener()
        self.sleep = sleep_fn

    def _request(self, method: str, path: str, *, headers: dict[str, str] | None = None,
                 body: bytes | None = None, timeout: float = 120.0, retries: int = 3) -> tuple[int, bytes]:
        url = path if path.startswith("http") else f"{self.base}{path}"
        hdrs = {"User-Agent": UA, "Accept": "application/json", "Cache-Control": "no-store"}
        if headers:
            hdrs.update(headers)
        for attempt in range(retries):
            req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
            try:
                with self.opener.open(req, timeout=timeout) as resp:
                    return int(getattr(resp, "status", 200)), resp.read()
            except urllib.error.HTTPError as e:
                raw = e.read()
                err = _parse_error(int(e.code), raw)
                if e.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                    retry_after = e.headers.get("Retry-After") if e.headers else None
                    wait = float(retry_after) if retry_after and retry_after.isdigit() else 3.0 * (attempt + 1)
                    self.sleep(wait)
                    continue
                raise err from None
            except urllib.error.URLError:
                if attempt < retries - 1:
                    self.sleep(3.0 * (attempt + 1))
                    continue
                raise
        raise RuntimeError(f"Exhausted retries for {url}")

    def get_public(self, path: str, timeout: float = 60.0, retries: int = 3) -> tuple[int, bytes]:
        return self._request("GET", path, timeout=timeout, retries=retries)

    def get_api(self, path: str, api_key: str, timeout: float = 120.0, retries: int = 3) -> tuple[int, bytes]:
        return self._request("GET", path, headers={"Authorization": f"Bearer {api_key}"},
                             timeout=timeout, retries=retries)


def _quantile(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    return float(s[lo] + (s[hi] - s[lo]) * (pos - lo))


def _median(vals: list[float]) -> float | None:
    return float(statistics.median(vals)) if vals else None


def _round_opt(val: float | None, ndigits: int = 2) -> float | None:
    return None if val is None else round(val, ndigits)


def audit_experiment(payload: dict, list_entry: dict | None = None, cluster_gap_s: float = 7200.0) -> dict:
    meta = payload["meta"]
    data = payload["data"]
    exp_name = meta["exp_name"]
    start_ns = parse_ns(meta["start"])
    stop_ns = parse_ns(meta["stop"])
    res_s = int(meta["resolution_seconds"])
    res_ns = res_s * NS_PER_S
    rec_start = meta.get("recording_start")
    rec_end = meta.get("recording_end")
    rec_days = (parse_ns(rec_end) - parse_ns(rec_start)) / NS_PER_DAY if rec_start and rec_end else None
    total_days = (stop_ns - start_ns) / NS_PER_DAY
    total_ceil = math.ceil(total_days) if total_days > 0 else 0
    rec_ceil = math.ceil(rec_days) if rec_days and rec_days > 0 else None

    expected_grid = math.ceil((stop_ns - start_ns) / res_ns) if res_ns > 0 and stop_ns > start_ns else 0
    spike_times: set[int] = set()
    any_trig_times: set[int] = set()
    rising_times: set[int] = set()
    rising_by_time: dict[int, int] = {}
    trig_series: dict[str, dict[str, int]] = {}
    rising_sum = 0
    falling_sum = 0
    zero_trig_rows = 0
    unexpected_channels = 0
    spike_rows = 0
    trigger_rows = 0
    other_rows = 0
    ch_values: dict[int, dict[int, float]] = {c: {} for c in range(32)}

    for row in data:
        t_ns = parse_ns(row["time"])
        kind = row["kind"]
        if kind == "spike-count":
            spike_rows += 1
            spike_times.add(t_ns)
            ch = int(row["series"])
            if 0 <= ch < 32:
                ch_values[ch][t_ns] = float(row["value"])
            else:
                unexpected_channels += 1
        elif kind == "triggers":
            trigger_rows += 1
            any_trig_times.add(t_ns)
            val = int(row["value"])
            if val <= 0:
                zero_trig_rows += 1
            edge = row["edge"]
            sid = str(row["series"])
            rec = trig_series.setdefault(sid, {"rising": 0, "falling": 0, "rising_buckets": 0, "falling_buckets": 0})
            if edge == "rising":
                rising_sum += val
                rec["rising"] += val
                if val > 0:
                    rec["rising_buckets"] += 1
                    rising_times.add(t_ns)
                    rising_by_time[t_ns] = rising_by_time.get(t_ns, 0) + val
            elif edge == "falling":
                falling_sum += val
                rec["falling"] += val
                if val > 0:
                    rec["falling_buckets"] += 1
        else:
            other_rows += 1

    sorted_spike_times = sorted(spike_times)
    sorted_rising = sorted(rising_times)
    gap_ns = int(cluster_gap_s * NS_PER_S)
    clusters = []
    for t_ns in sorted_rising:
        cnt = rising_by_time[t_ns]
        if not clusters or (t_ns - clusters[-1]["end_ns"]) > gap_ns:
            clusters.append({"start_ns": t_ns, "end_ns": t_ns, "n_buckets": 1, "rising_sum": cnt})
        else:
            clusters[-1]["end_ns"] = t_ns
            clusters[-1]["n_buckets"] += 1
            clusters[-1]["rising_sum"] += cnt
    clusters_out = [
        {"start": format_ns(c["start_ns"]), "end": format_ns(c["end_ns"]),
         "n_buckets": c["n_buckets"], "rising_sum": c["rising_sum"]}
        for c in clusters
    ]
    first_trig_ns = sorted_rising[0] if sorted_rising else None
    pre_trig_quiet_h = (
        round(sum(1 for t in sorted_spike_times if t < first_trig_ns) * res_s / 3600.0, 4)
        if first_trig_ns is not None else None
    )

    excluded_for_quiet: set[int] = set()
    for t_ns in any_trig_times:
        excluded_for_quiet.add(t_ns)
        excluded_for_quiet.add(t_ns - res_ns)
        excluded_for_quiet.add(t_ns + res_ns)
    quiet_times = [t for t in sorted_spike_times if t not in excluded_for_quiet]
    trig_spike_times = [t for t in sorted_spike_times if t in rising_times]
    n_quiet = len(quiet_times)
    q1_end = max(1, n_quiet // 4) if n_quiet else 0
    q4_start = n_quiet - q1_end if n_quiet else 0
    q1_times = quiet_times[:q1_end]
    q4_times = quiet_times[q4_start:]

    overall_max_spm = None
    overall_max_type = None
    overall_max_ch = None
    for ch in range(32):
        for t_ns, val in ch_values[ch].items():
            if overall_max_spm is None or val > overall_max_spm:
                overall_max_spm = val
                overall_max_ch = ch
                if t_ns in rising_times:
                    overall_max_type = "trigger"
                elif t_ns in excluded_for_quiet:
                    overall_max_type = "adjacent"
                else:
                    overall_max_type = "quiet"

    channels_out = {}
    for ch in range(32):
        cmap = ch_values[ch]
        nm_q = [cmap[t] for t in quiet_times if t in cmap]
        zf_q = [cmap.get(t, 0.0) for t in quiet_times]
        trig_v = [cmap[t] for t in trig_spike_times if t in cmap]
        channels_out[str(ch)] = {
            "quiet_obs": len(nm_q),
            "quiet_obs_frac": round(len(nm_q) / n_quiet, 6) if n_quiet else 0.0,
            "quiet_median_nm": _round_opt(_median(nm_q), 3),
            "quiet_median_zf": _round_opt(_median(zf_q), 3),
            "quiet_mean_zf": _round_opt(sum(zf_q) / n_quiet, 3) if n_quiet else None,
            "quiet_p95_zf": _round_opt(_quantile(zf_q, 0.95), 3),
            "quiet_max": _round_opt(max(nm_q), 3) if nm_q else None,
            "trigger_max": _round_opt(max(trig_v), 3) if trig_v else None,
        }

    mea_type = meta.get("mea_type")
    groups = (
        {f"org{i}": list(range(i * 8, (i + 1) * 8)) for i in range(4)}
        if mea_type != "1x32"
        else {"all32": list(range(32))}
    )
    organoids_out = {}
    for gname, chs in groups.items():
        ch_obs_fracs = [channels_out[str(c)]["quiet_obs_frac"] for c in chs]
        ch_with_data = sum(1 for c in chs if channels_out[str(c)]["quiet_obs"] > 0)
        ch_means_zf = [channels_out[str(c)]["quiet_mean_zf"] or 0.0 for c in chs]
        all_nm = [ch_values[c][t] for c in chs for t in quiet_times if t in ch_values[c]]
        all_zf = [ch_values[c].get(t, 0.0) for c in chs for t in quiet_times]
        all_trig = [ch_values[c][t] for c in chs for t in trig_spike_times if t in ch_values[c]]
        early_vals = [ch_values[c].get(t, 0.0) for c in chs for t in q1_times]
        late_vals = [ch_values[c].get(t, 0.0) for c in chs for t in q4_times]
        early_mean = sum(early_vals) / len(early_vals) if early_vals else None
        late_mean = sum(late_vals) / len(late_vals) if late_vals else None
        ratio = (late_mean / early_mean) if (early_mean and late_mean is not None and early_mean > 0) else None

        def _cnt(field: str, thr: float) -> int:
            return sum(1 for c in chs if (channels_out[str(c)][field] or 0.0) >= thr)

        organoids_out[gname] = {
            "channels": chs,
            "ch_with_data": ch_with_data,
            "obs_frac_median": _round_opt(_median(ch_obs_fracs), 4),
            "ch_ge6_nm": _cnt("quiet_median_nm", 6.0),
            "ch_ge6_zf": _cnt("quiet_median_zf", 6.0),
            "ch_ge24_nm": _cnt("quiet_median_nm", 24.0),
            "ch_ge24_zf": _cnt("quiet_median_zf", 24.0),
            "ch_ge60_nm": _cnt("quiet_median_nm", 60.0),
            "ch_ge60_zf": _cnt("quiet_median_zf", 60.0),
            "median_ch_mean_zf": _round_opt(_median(ch_means_zf), 2),
            "median_all_nm": _round_opt(_median(all_nm), 2),
            "mean_all_zf": _round_opt(sum(all_zf) / len(all_zf), 2) if all_zf else None,
            "p95_zf": _round_opt(_quantile(all_zf, 0.95), 2),
            "quiet_max": _round_opt(max(all_nm), 2) if all_nm else None,
            "trigger_max": _round_opt(max(all_trig), 2) if all_trig else None,
            "early_q1_mean": _round_opt(early_mean, 2),
            "late_q4_mean": _round_opt(late_mean, 2),
            "late_to_early_ratio": _round_opt(ratio, 3),
        }

    inconsistencies = []
    meta_tc = meta.get("trigger_count")
    if meta_tc != rising_sum or meta_tc != falling_sum:
        inconsistencies.append(f"trigger_count mismatch: meta={meta_tc}, rising={rising_sum}, falling={falling_sum}")
    if list_entry is not None and list_entry.get("trigger_count") != meta_tc:
        inconsistencies.append(f"list trigger_count={list_entry.get('trigger_count')} != meta={meta_tc}")
    if meta.get("row_count") != len(data):
        inconsistencies.append(f"row_count={meta.get('row_count')} != len(data)={len(data)}")
    if unexpected_channels:
        inconsistencies.append(f"unexpected_channels={unexpected_channels}")
    if zero_trig_rows:
        inconsistencies.append(f"zero_trig_rows={zero_trig_rows}")

    return {
        "exp_name": exp_name,
        "meta": meta,
        "timing": {
            "total_span_days": round(total_days, 6),
            "total_span_days_ceil": total_ceil,
            "est_offline_usd_span": total_ceil * PRICE_PER_DAY_USD,
            "recording_span_days": round(rec_days, 6) if rec_days is not None else None,
            "recording_span_days_ceil": rec_ceil,
            "est_offline_usd_rec": rec_ceil * PRICE_PER_DAY_USD if rec_ceil is not None else None,
        },
        "coverage": {
            "resolution_seconds": res_s,
            "expected_grid_buckets": expected_grid,
            "observed_spike_buckets": len(sorted_spike_times),
            "gap_fraction": round(1.0 - len(sorted_spike_times) / expected_grid, 6) if expected_grid else 0.0,
            "observed_spike_hours": round(len(sorted_spike_times) * res_s / 3600.0, 4),
            "quiet_buckets": n_quiet,
            "trigger_spike_buckets": len(trig_spike_times),
            "spike_rows": spike_rows,
            "trigger_rows": trigger_rows,
            "other_rows": other_rows,
        },
        "triggers": {
            "meta_trigger_count": meta_tc,
            "rising_sum": rising_sum,
            "falling_sum": falling_sum,
            "rising_buckets": len(sorted_rising),
            "series_counts": dict(sorted(trig_series.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else kv[0])),
            "cluster_count": len(clusters_out),
            "first_trigger": format_ns(sorted_rising[0]) if sorted_rising else None,
            "last_trigger": format_ns(sorted_rising[-1]) if sorted_rising else None,
            "quiet_hours_before_first_trigger": pre_trig_quiet_h,
            "clusters": clusters_out,
        },
        "activity": {
            "overall_max_spm": _round_opt(overall_max_spm, 2),
            "overall_max_type": overall_max_type,
            "overall_max_channel": overall_max_ch,
            "organoids": organoids_out,
            "channels": channels_out,
        },
        "inconsistencies": inconsistencies,
    }


def build_audit(out_dir: Path, expected_names: list[str] | None = None) -> dict:
    exp_path = out_dir / "experiments.json"
    list_by_name = {}
    ordered_names = []
    if exp_path.exists():
        exp_doc = json.loads(exp_path.read_text())
        for row in exp_doc.get("data", []):
            list_by_name[row["exp_name"]] = row
            if expected_names is None or row["exp_name"] in expected_names:
                ordered_names.append(row["exp_name"])
    life_dir = out_dir / "lifetimes"
    if life_dir.exists():
        for p in sorted(life_dir.glob("*.json")):
            if p.stem not in ordered_names and (expected_names is None or p.stem in expected_names):
                ordered_names.append(p.stem)

    meta_keys: set[str] = set()
    data_keys: set[str] = set()
    kinds: set[str] = set()
    edges: set[str | None] = set()
    statuses: set[str | None] = set()
    mea_types: set[str | None] = set()
    immutable_true = []
    immutable_false = []
    results = []
    all_inconsistencies = {}

    for name in ordered_names:
        p = life_dir / f"{name}.json"
        if not p.exists():
            all_inconsistencies[name] = ["missing lifetime file"]
            continue
        payload = json.loads(p.read_text())
        meta = payload.get("meta", {})
        meta_keys.update(meta.keys())
        statuses.add(meta.get("status"))
        mea_types.add(meta.get("mea_type"))
        if meta.get("immutable") is True:
            immutable_true.append(name)
        elif meta.get("immutable") is False:
            immutable_false.append(name)
        for row in payload.get("data", []):
            data_keys.update(row.keys())
            kinds.add(row.get("kind"))
            edges.add(row.get("edge"))
        rec = audit_experiment(payload, list_by_name.get(name))
        if rec["inconsistencies"]:
            all_inconsistencies[name] = rec["inconsistencies"]
        results.append(rec)

    def _rank_key(r: dict) -> tuple:
        orgs = r["activity"]["organoids"].values()
        sustained_orgs = sum(1 for o in orgs if (o["ch_ge24_zf"] >= 3) and ((o["late_q4_mean"] or 0.0) >= 15.0))
        active_ch_24 = sum(o["ch_ge24_zf"] for o in orgs)
        best_late = max((o["late_q4_mean"] or 0.0) for o in orgs) if orgs else 0.0
        best_mean = max((o["mean_all_zf"] or 0.0) for o in orgs) if orgs else 0.0
        return (sustained_orgs, active_ch_24, round(best_late, 2), round(best_mean, 2), -r["coverage"]["gap_fraction"])

    ranked = [r["exp_name"] for r in sorted(results, key=_rank_key, reverse=True)]
    return {
        "schema_inventory": {
            "experiment_count": len(results),
            "meta_keys": sorted(meta_keys),
            "data_keys": sorted(data_keys),
            "kinds": sorted(k for k in kinds if k is not None),
            "edges": sorted((e for e in edges if e is not None)) + ([None] if None in edges else []),
            "statuses": sorted(s for s in statuses if s is not None),
            "mea_types": sorted(m for m in mea_types if m is not None),
            "immutable_true": immutable_true,
            "immutable_false": immutable_false,
        },
        "inconsistencies": all_inconsistencies,
        "ranked_by_activity": ranked,
        "experiments": results,
    }


def _check_file(base_dir: Path, rel: str, expected_bytes: int, expected_sha256: str) -> str | None:
    p = base_dir / rel
    if not p.exists():
        return f"missing: {rel}"
    raw = p.read_bytes()
    if len(raw) != expected_bytes:
        return f"size mismatch {rel}: got {len(raw)} expected {expected_bytes}"
    digest = sha256_bytes(raw)
    if digest != expected_sha256:
        return f"sha256 mismatch {rel}: got {digest} expected {expected_sha256}"
    return None


def verify_manifest(out_dir: Path) -> dict:
    errors = []
    checked = 0
    found_manifests = 0

    manifest_path = out_dir / "manifest.json"
    req_exps = None
    if manifest_path.exists():
        found_manifests += 1
        man = json.loads(manifest_path.read_text())
        req_exps = man.get("requested_experiments")
        for rel, info in sorted(man.get("files", {}).items()):
            checked += 1
            err = _check_file(out_dir, rel, info["bytes"], info["sha256"])
            if err:
                errors.append(err)

    api_dir = out_dir / "api"
    if api_dir.exists():
        for mp in sorted(api_dir.glob("manifest_*.json")):
            found_manifests += 1
            man = json.loads(mp.read_text())
            for chunk in man.get("chunks", []):
                checked += 1
                err = _check_file(api_dir, chunk["file"], chunk["bytes"], chunk["sha256"])
                if err:
                    errors.append(f"api/{err}")

    if found_manifests == 0:
        return {"ok": False, "checked": 0, "experiments": 0, "errors": ["no manifest.json or api/manifest_*.json found"]}
    if errors:
        return {"ok": False, "checked": checked, "experiments": 0, "errors": errors}

    exp_count = 0
    if (out_dir / "experiments.json").exists() or (out_dir / "lifetimes").exists():
        audit = build_audit(out_dir, expected_names=req_exps)
        exp_count = audit["schema_inventory"]["experiment_count"]
        for exp_name, probs in audit["inconsistencies"].items():
            for prob in probs:
                errors.append(f"audit {exp_name}: {prob}")
    return {"ok": len(errors) == 0, "checked": checked, "experiments": exp_count, "errors": errors}


def format_audit_table(audit: dict) -> str:
    by_name = {r["exp_name"]: r for r in audit["experiments"]}
    lines = [
        "exp   | elab | status | imm   | days(usd)  | gap%  | trigs(cl)  | active_orgs(>=24zf>=3) | best_org_mean | best_org_late | max_spm(type)",
        "------+------+--------+-------+------------+-------+------------+------------------------+---------------+---------------+--------------",
    ]
    for name in audit["ranked_by_activity"]:
        r = by_name[name]
        m = r["meta"]
        t = r["timing"]
        c = r["coverage"]
        tr = r["triggers"]
        orgs = list(r["activity"]["organoids"].values())
        n_act = sum(1 for o in orgs if o["ch_ge24_zf"] >= 3)
        best_mean = max((o["mean_all_zf"] or 0.0) for o in orgs) if orgs else 0.0
        best_late = max((o["late_q4_mean"] or 0.0) for o in orgs) if orgs else 0.0
        lines.append(
            f"{name:5s} | {str(m.get('elab_experiment_id') or ''):4s} | {str(m.get('status') or ''):6s} | "
            f"{str(m.get('immutable')):5s} | {t['total_span_days']:4.2f}d(${t['est_offline_usd_span']:3d}) | "
            f"{c['gap_fraction'] * 100:5.1f} | {tr['rising_sum']:5d}({tr['cluster_count']:2d})  | "
            f"{n_act:22d} | {best_mean:13.1f} | {best_late:13.1f} | "
            f"{(r['activity']['overall_max_spm'] or 0.0):6.1f}({r['activity']['overall_max_type']})"
        )
    return "\n".join(lines)


def fetch_openapi(client: SpikeHubClient, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    man = json.loads(manifest_path.read_text()) if manifest_path.exists() else {
        "schema_version": 1, "base_url": client.base, "files": {},
    }
    man["base_url"] = client.base
    man["fetched_at"] = format_ns(int(time.time() * NS_PER_S))
    status, openapi_raw = client.get_public("/openapi.json", timeout=60.0)
    spec = json.loads(openapi_raw.decode("utf-8"))
    rec = write_atomic(out_dir / "openapi.json", openapi_raw)
    man["files"]["openapi.json"] = rec | {
        "url": f"{client.base}/openapi.json",
        "http_status": status,
        "openapi_version": spec.get("openapi"),
        "info_version": spec.get("info", {}).get("version"),
        "paths": sorted(spec.get("paths", {}).keys()),
    }
    write_atomic(manifest_path, json.dumps(man, indent=1, sort_keys=True).encode("utf-8") + b"\n")
    return man["files"]["openapi.json"]


def _suggested_step_ns(err: SpikeHubError, current_ns: int) -> int:
    sugg = err.details.get("suggested_interval") if isinstance(err.details, dict) else None
    if isinstance(sugg, dict) and "start" in sugg and "stop" in sugg:
        try:
            cand = parse_ns(sugg["stop"]) - parse_ns(sugg["start"])
            if 0 < cand < current_ns:
                return cand
        except Exception:
            pass
    return max(1, current_ns // 2)


def fetch_api(client: SpikeHubClient, api_key: str, out_dir: Path, endpoint: str, *,
              experiment: str | None = None, start: str | None = None, stop: str | None = None,
              channels: list[int] | None = None, chunk_s: float | None = None,
              min_chunk_s: float = 0.1, max_calls: int = 10) -> dict:
    if max_calls <= 0:
        raise ValueError("max_calls must be positive")
    api_dir = out_dir / "api"
    calls_used = 0
    saved = []

    if endpoint == "experiments":
        all_rows = []
        offset = 0
        last_meta = {}
        while True:
            if calls_used >= max_calls:
                raise SpikeHubError(429, "call_budget_reached",
                                    f"Stopped after {calls_used} calls (--max-calls {max_calls}) at offset={offset}",
                                    {"resume_offset": offset})
            path = f"/api/v1/experiments?offset={offset}&limit=100"
            _, raw = client.get_api(path, api_key)
            calls_used += 1
            page = json.loads(raw.decode("utf-8"))
            rows = page.get("data", [])
            all_rows.extend(rows)
            last_meta = page.get("meta", {})
            if len(rows) < 100:
                break
            offset += len(rows)
        merged = {"data": all_rows, "meta": dict(last_meta) | {"offset": 0, "row_count": len(all_rows)}}
        rel = "experiments.json"
        info = write_atomic(api_dir / rel, json.dumps(merged, indent=1, sort_keys=True).encode("utf-8") + b"\n")
        saved.append({"file": rel, "rows": len(all_rows), **info, "url": f"{client.base}/api/v1/experiments"})
    elif endpoint == "info":
        if not experiment:
            raise SystemExit("--experiment is required for endpoint 'info'")
        path = f"/api/v1/experiments/{urllib.parse.quote(experiment, safe='')}/info"
        _, raw = client.get_api(path, api_key)
        calls_used += 1
        rel = f"{experiment}/info.json"
        info = write_atomic(api_dir / rel, raw)
        saved.append({"file": rel, **info, "url": f"{client.base}{path}"})
    elif endpoint in API_MAX_WINDOW_S:
        if not start or not stop:
            raise SystemExit("--start and --stop (RFC3339 UTC) are required for windowed endpoints")
        if endpoint in EXP_DATA_ENDPOINTS and not experiment:
            raise SystemExit(f"--experiment is required for endpoint {endpoint!r}")
        if channels and endpoint not in CHANNEL_ENDPOINTS:
            raise SystemExit(f"--channels is not allowed for endpoint {endpoint!r}")
        start_ns, stop_ns = parse_ns(start), parse_ns(stop)
        if stop_ns <= start_ns:
            raise SystemExit("--stop must be strictly after --start")
        max_w = API_MAX_WINDOW_S[endpoint]
        step_ns = int(min(chunk_s if chunk_s is not None else max_w, max_w) * NS_PER_S)
        min_step_ns = max(1, int(min_chunk_s * NS_PER_S))
        cur = start_ns
        idx = 0
        base_path = (
            f"/api/v1/{endpoint}" if endpoint in LAB_ENDPOINTS
            else f"/api/v1/experiments/{urllib.parse.quote(experiment or '', safe='')}/{endpoint}"
        )
        prefix = endpoint if endpoint in LAB_ENDPOINTS else f"{experiment}/{endpoint}"
        while cur < stop_ns:
            if calls_used >= max_calls:
                raise SpikeHubError(429, "call_budget_reached",
                                    f"Stopped after {calls_used} calls (--max-calls {max_calls}) at {format_ns(cur)}",
                                    {"resume_start": format_ns(cur), "stop": format_ns(stop_ns)})
            nxt = min(cur + step_ns, stop_ns)
            q = [("start", format_ns(cur)), ("stop", format_ns(nxt))]
            if channels:
                q.extend(("channels", str(c)) for c in channels)
            path = f"{base_path}?{urllib.parse.urlencode(q)}"
            calls_used += 1
            try:
                _, raw = client.get_api(path, api_key)
            except SpikeHubError as e:
                if e.status == 422 and e.code == "query_too_large" and (nxt - cur) > min_step_ns:
                    step_ns = max(min_step_ns, _suggested_step_ns(e, nxt - cur))
                    continue
                raise
            parsed = json.loads(raw.decode("utf-8"))
            rel = f"{prefix}/chunk_{idx:04d}.json"
            info = write_atomic(api_dir / rel, raw)
            saved.append({"file": rel, "start": format_ns(cur), "stop": format_ns(nxt),
                          "rows": len(parsed.get("data", [])), **info, "url": f"{client.base}{path}"})
            cur = nxt
            idx += 1
    else:
        raise SystemExit(f"Unsupported endpoint: {endpoint}")

    man = {
        "schema_version": 1,
        "base_url": client.base,
        "endpoint": endpoint,
        "experiment": experiment,
        "calls_used": calls_used,
        "fetched_at": format_ns(int(time.time() * NS_PER_S)),
        "chunks": saved,
    }
    man_name = f"manifest_{endpoint}_{experiment or 'lab'}.json"
    write_atomic(api_dir / man_name, json.dumps(man, indent=1, sort_keys=True).encode("utf-8") + b"\n")
    return man


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="spikehub_fetch.py")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("fetch-openapi")
    sub.add_parser("audit")
    sub.add_parser("verify")

    p_api = sub.add_parser("fetch-api")
    p_api.add_argument("--api-key")
    p_api.add_argument("--api-key-file", type=Path)
    p_api.add_argument("--endpoint", required=True, choices=sorted(["experiments", "info", *API_MAX_WINDOW_S]))
    p_api.add_argument("--experiment")
    p_api.add_argument("--start")
    p_api.add_argument("--stop")
    p_api.add_argument("--channels", nargs="+", type=int)
    p_api.add_argument("--chunk-s", type=float)
    p_api.add_argument("--min-chunk-s", type=float, default=0.1)
    p_api.add_argument("--max-calls", type=int, default=10)

    args = ap.parse_args(argv)
    if args.cmd == "fetch-openapi":
        info = fetch_openapi(SpikeHubClient(base=args.base), args.out)
        print(json.dumps(info, indent=1))
        return 0
    if args.cmd == "audit":
        audit = build_audit(args.out)
        write_atomic(args.out / "audit.json", json.dumps(audit, indent=1, sort_keys=True).encode("utf-8") + b"\n")
        print(format_audit_table(audit))
        return 0
    if args.cmd == "verify":
        res = verify_manifest(args.out)
        print(json.dumps(res, indent=1))
        return 0 if res["ok"] else 1
    if args.cmd == "fetch-api":
        key = load_api_key(args)
        man = fetch_api(SpikeHubClient(base=args.base), key, args.out, args.endpoint,
                        experiment=args.experiment, start=args.start, stop=args.stop,
                        channels=args.channels, chunk_s=args.chunk_s,
                        min_chunk_s=args.min_chunk_s, max_calls=args.max_calls)
        print(json.dumps(man, indent=1))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
