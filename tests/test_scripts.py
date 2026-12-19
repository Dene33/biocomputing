import importlib.util
import json
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


CP = load("cartpole_replication")


def test_job_key_changes_with_every_setting():
    base = {"scale": 0.0, "rule": "additive", "eta": 0.0, "w_max_inh": 30.0, "floor": 0.5, "seconds": 600.0,
            "rest_s": 20.0}
    k = CP.job_key("drift_x0", base)
    assert k.startswith("drift_x0_") and CP.job_key("drift_x0", dict(reversed(base.items()))) == k
    for field, other in (("floor", 1.0), ("seconds", 300.0), ("rest_s", 2.0), ("rule", "multiplicative")):
        assert CP.job_key("drift_x0", base | {field: other}) != k


def drift_row(seed, scale, homeo, minutes, shift=0.0, rate=1.0, rule="additive"):
    rng = np.random.default_rng([seed, minutes])
    g = 2.0 * np.eye(2) + 0.5 * (1 - np.eye(2)) + rng.normal(0.0, 0.1, (minutes, 2, 2))
    g[-3:, 0, 1] += shift
    return {"seed": seed, "scale": scale, "homeo": homeo, "eta": 0.0, "rule": rule, "seconds": 60.0 * minutes,
            "gain_60s": g.tolist(), "rate_ratio": rate}


def test_pathway_reading_needs_full_length_arms():
    def arms(minutes, shift):
        return [drift_row(s, x, h, minutes, shift if x else 0.0)
                for s in (0, 1, 2) for x, h in ((0.0, 0.0), (1.0, 1e-5))]

    assert CP.pathways_vs_off(arms(10, 0.0))["reading"]
    moved = CP.pathways_vs_off(arms(10, 5.0))
    assert moved["moved_at_eta"] == 3 and not moved["reading"]
    short = CP.pathways_vs_off(arms(2, 5.0))
    assert short["moved_at_eta"] is None and not short["reading"]
    assert not short["per_culture"]["0"]["x1_homeo1e-05"]["tested"]
    assert CP.pathways_vs_off([])["moved_at_eta"] is None


def test_gate_b1_needs_full_length_arms_and_additive_stdp():
    def rows(minutes, rule="additive"):
        arms = ((0.0, 0.0, 1.0), (0.0, 1e-5, 1.0), (1.0, 1e-5, 1.2), (1.0, 0.0, 5.0))
        return [drift_row(s, x, h, minutes, rate=r, rule=rule if x else "additive")
                for s in (0, 1, 2) for x, h, r in arms]

    full = CP.drift_summary(rows(10), "additive")
    assert full["gate_B1"]["tested"] and full["gate_B1"]["pass"]
    short = CP.gate_b1(rows(2))
    assert not short["tested"] and not short["pass"]
    other = CP.drift_summary(rows(10, "multiplicative"), "multiplicative")
    assert "gate_B1" not in other and other["stdp_rule"] == "multiplicative"


RD = load("real_drift")


def test_ratios_against_a_silent_or_negative_baseline_are_nan():
    g = np.full((RD.MIN_MINUTES, 2, 2), 0.3)
    g[:3] = [[-0.1, -0.05], [-0.1, -0.05]]
    w = RD.window_stats(g, 0.0, np.ones(RD.MIN_MINUTES))
    assert np.isnan(w["detectable_vs_pref"]) and np.isnan(w["rate_ratio_first30"]) and w["rate_ratio_first3"] == 1.0


def null_run(start, rate):
    return {"mixed_encoders": False, "encoders": [1, 2], "start_time": start, "exp_type": "none", "train_pulses": 0,
            "gain_run": np.eye(2), "rate_hz": rate, "end_offset_s": 900.0}


def test_hours_leave_out_a_session_whose_first_null_run_is_silent():
    times = ["2023-11-24T10:00:00", "2023-11-24T12:00:00", "2023-11-24T14:00:00"]
    hours, _, silent = RD.sessions({"live": [null_run(t, r) for t, r in zip(times, (2.0, 3.0, 1.0))],
                                    "silent": [null_run(t, r) for t, r in zip(times, (0.0, 3.0, 1.0))]})
    assert [h["exp"] for h in hours] == ["live"] and silent == ["silent"]
    s = RD.hours_summary(hours, silent)
    assert s["sessions"] == 1 and s["span_h"] == [4.0, 4.0]
    assert s["rate_vs_first"]["median"] == 1.0 and s["rate_vs_first_max"] == 1.5
    assert s["sessions_in_band_every_run"] == 0


def test_time_gaps_do_not_depend_on_the_machine_zone(monkeypatch):
    import time

    monkeypatch.setenv("TZ", "Europe/Berlin")
    time.tzset()
    try:
        assert RD.hours_apart("2024-03-31T01:30:00", "2024-03-31T03:30:00") == 2.0
    finally:
        monkeypatch.undo()
        time.tzset()


def test_closed_loop_files_are_keyed_by_their_settings():
    clv, cls, o = load("closed_loop_vestibular"), load("closed_loop_sessions"), Path("out")
    sz = {"data": "d.pkl", "replay_steps": 0, "seconds": 20.0, "edit": "gain"}
    f = clv.episode_file(o, "s12", "culture_edit", 9000, sz)
    for k, v in (("edit", "affine"), ("seconds", 10.0), ("data", "e.pkl"), ("replay_steps", 300)):
        assert clv.episode_file(o, "s12", "culture_edit", 9000, sz | {k: v}) != f
    assert clv.setup_stem("s12", "live", sz | {"edit": "affine", "seconds": 1.0}) == clv.setup_stem("s12", "live", sz)
    s2 = {"data": "d.pkl", "a1": "a1", "recal_steps": 3000, "seconds": 20.0}
    assert cls.a1_setup(s2, "s32") == Path("a1") / "setups" / f"{clv.setup_stem('s32', 'live', sz)}.pkl"
    e = cls.episode_file(o, "s32", "day1", "stale", 9200, s2)
    for k, v in (("a1", "b"), ("recal_steps", 300), ("seconds", 10.0), ("data", "e.pkl")):
        assert cls.episode_file(o, "s32", "day1", "stale", 9200, s2 | {k: v}) != e


def test_no_atomic_float_sums_outside_the_reviewed_places():
    import re

    reviewed = {"src/biocompute/culture/network.py": "the CPU branch of substep (no atomics on the CPU)",
                "src/biocompute/mea/electrodes.py": "integer spike counts, exact in any order",
                "scripts/takeover_rerun.py": "numpy on the CPU (bincount with weights): sums in a fixed order",
                "scripts/structure_organoid.py": "numpy on the CPU (bincount with weights): sums in a fixed order"}
    pat = re.compile(r"index_add_|scatter_add|scatter_reduce|index_reduce|accumulate=True|bincount\([^)]*weights")
    root = SCRIPTS.parent
    found = {str(p.relative_to(root)) for p in [*root.glob("src/**/*.py"), *SCRIPTS.glob("*.py")]
             if pat.search(p.read_text())}
    assert found <= set(reviewed), found - set(reviewed)


REVIEWED_COMMENTS = {
    "scripts/closed_loop_vestibular.py": {
        "# close() + join(), not the context manager: its terminate() hangs on workers that catch SIGTERM."},
    "scripts/bl1_drift.py": {
        "# close() + join(), not the context manager: its terminate() hangs on workers that catch SIGTERM.",
        "# once: a second SIGTERM mid-unwind must not escape _guarded",
        "# a later SIGTERM must not raise Stopped inside the pool's own code",
        "# several arms share the 8 GB GPU"},
    "scripts/cartpole_replication.py": {"# an idle pool's shutdown can hang on workers that catch SIGTERM"},
    "src/biocompute/culture/network.py": {
        "# Built on the CPU: the sort's temporaries would crowd the GPU.",
        "# An ordered sum, so runs repeat bit for bit; index_add_ on the GPU sums with atomics in a varying order."},
    "src/biocompute/culture/plasticity.py": {"# a state saved from other rules must not load partly"},
    "scripts/burst_spread.py": {"# ts is time-ordered, so within a square the order stays by time"},
    "scripts/public_data_targets.py": {"# e.g. 5-3-24: the archived copy always ends at the same byte"},
    "wsp/controller/track_b.py": {
        "# Action indices (policy order) and mirror signs: the right leg's pitch axes point the other way."},
    "src/biocompute/robot/asimov.py": {
        "# _MujocoRobot reads the limits from its run, so give it a copy with the weakened limits."},
}
MARKDOWN = {"README.md", "docs/literature-notes.md", "docs/next-steps.md", "docs/organoid-control-ideas.md",
            "docs/route-to-computation.md", "outputs/report.md", "wsp/controller/log.md", "wsp/controller/program.md"}


def repo_files(pattern):
    import subprocess

    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard", pattern], cwd=SCRIPTS.parent,
                         capture_output=True, text=True, check=True).stdout
    return sorted(set(out.split()))


def prose_in(path, src):
    import ast
    import io
    import re
    import tokenize

    found = [f"{path}:{n.lineno} docstring" for n in ast.walk(ast.parse(src))
             if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)]
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if (t.type == tokenize.COMMENT and not re.match(r"#\s*noqa\b", t.string)
                and t.string not in REVIEWED_COMMENTS.get(path, ())):
            found.append(f"{path}:{t.start[0]} {t.string}")
    return found


def test_no_docstrings_or_prose_comments():
    root = SCRIPTS.parent
    found = [f for p in repo_files("*.py") if (root / p).exists() for f in prose_in(p, (root / p).read_text())]
    assert not found, found


def test_prose_check_catches_docstrings_and_unreviewed_comments():
    src = '"""Module."""\nx = 1  # why\n"""attr"""\ndef f():\n    """Doc."""\n    return x  # noqa: E731\n'
    assert [f.split(" ")[0] for f in prose_in("scripts/new.py", src)] == [
        "scripts/new.py:1", "scripts/new.py:3", "scripts/new.py:5", "scripts/new.py:2"]
    kept = "# a state saved from other rules must not load partly"
    assert prose_in("src/biocompute/culture/plasticity.py", f"x = 1  {kept}\n") == []
    assert prose_in("scripts/other.py", f"x = 1  {kept}\n") != []


def test_no_new_markdown():
    assert set(repo_files("*.md")) == MARKDOWN, set(repo_files("*.md")) ^ MARKDOWN


def test_finalspark_derived_tables_stay_out_of_git():
    import subprocess

    derived = ["outputs/day_drift/day_drift.json", "outputs/day_drift/real_*.json", "outputs/real_pathways/*",
               "outputs/organoid_scorecard/spontaneous.json", "outputs/public_data/raw/*", "outputs/replay_page/*"]
    tracked = subprocess.run(["git", "ls-files", "--", *derived], cwd=SCRIPTS.parent, capture_output=True, text=True,
                             check=True).stdout.split()
    assert not tracked, tracked
    for probe in ("outputs/real_pathways/probe.json", "outputs/replay_page/probe.json"):
        assert subprocess.run(["git", "check-ignore", "-q", str(SCRIPTS.parent / probe)], cwd=SCRIPTS.parent).returncode == 0


LEDGER = load("ledger")


def test_ledger_records_are_consistent():
    from datetime import date

    L = LEDGER
    ids = [e.id for e in L.EXPERIMENTS]
    assert len(ids) == len(set(ids))
    assert [e.date for e in L.EXPERIMENTS] == sorted(e.date for e in L.EXPERIMENTS)
    known, used = L.settings(), set()
    for i, e in enumerate(L.EXPERIMENTS):
        date.fromisoformat(e.date)
        assert e.track in L.TRACKS and e.verdict in L.VERDICTS and e.q and e.why, e.id
        assert set(e.after) <= set(ids[:i]), e.id
        used |= {k for a in e.arms.values() for k in a.changes}
    fids = [f.id for f in L.FINDINGS]
    assert len(fids) == len(set(fids))
    for f in L.FINDINGS:
        assert f.status in L.STATUS and f.evidence and set(f.evidence) <= set(ids), f.id
        used |= set(f.about)
    assert used <= known, used - known
    assert set(L.KNOBS) <= used, set(L.KNOBS) - used
    assert set(L.KNOBS).isdisjoint(L.model_settings())


def test_ledger_commits_exist_and_every_tracked_result_is_cited():
    import fnmatch
    import subprocess

    L = LEDGER
    tracked = L.tracked_results()
    for e in L.EXPERIMENTS:
        if e.commit:
            ok = subprocess.run(["git", "cat-file", "-e", f"{e.commit}^{{commit}}"], cwd=SCRIPTS.parent).returncode
            assert ok == 0, (e.id, e.commit)
        for pat in e.result:
            assert any(fnmatch.fnmatch(p, pat) for p in tracked), (e.id, pat)
    for pat in L.NOT_RESULTS:
        assert any(fnmatch.fnmatch(p, pat) for p in tracked), pat
    assert [p for p in tracked if not L.cited(p)] == []
    assert not L.cited("outputs/new_probe/results.json")


def test_ledger_query_finds_settings_records_and_nothing():
    import subprocess
    import sys

    def run(*a):
        return subprocess.run([sys.executable, "-I", str(SCRIPTS / "ledger.py"), *a], capture_output=True, text=True,
                              check=True).stdout

    assert "recovery-circle" in run("stp_tau_rec_ms") and "F-pretest-2" in run("stp_tau_rec_ms")
    assert "commit: a26510b" in run("--full", "F-axon-reach")
    assert "== findings: open" in run()
    assert "nothing recorded" in run("no_such_setting")
    track_f = run("F").splitlines()[1:]
    assert track_f and len(track_f) == sum(e.track == "F" for e in LEDGER.EXPERIMENTS)
    out = json.loads(run("--json"))
    assert [e["id"] for e in out["experiments"]] == [e.id for e in LEDGER.EXPERIMENTS]


def test_a2c_refit_edit_recovers_the_channel_and_scores_the_rest():
    from biocompute.eval.dish_channel import IMU_SPREAD

    cls = load("closed_loop_sessions")
    rng = np.random.default_rng(0)
    stand = np.array([0.0, 0.002, 0.0, -0.063, -0.005, -0.998])
    T = stand + rng.normal(0, 1, (3000, 6)) * np.r_[IMU_SPREAD[:5], 0]
    g, a = np.array([0.7, 0.8, 0.9, 0.6, 0.75]), np.array([-0.03, 0.01, 0.09, -0.03, 0.0])
    P = T.copy()
    P[:, :5] = a + g * T[:, :5] + rng.normal(0, 0.2, (3000, 5)) * IMU_SPREAD[:5]
    e = cls.refit_edit(T, P, stand, 500)
    assert e["steps"] == 500 and 0 < e["in_range"] <= 500
    assert np.allclose(e["gain"], g, atol=0.05) and np.allclose(e["intercept"], a, atol=0.01)
    assert e["rest_in_range"] > 2000 and np.abs(e["rest_bias"]).max() < 0.1
    assert "rest_bias" not in cls.refit_edit(T, P, stand, 3000)
    P[:, 0] = 0.01 * T[:, 0]
    assert cls.refit_edit(T, P, stand, 500)["gain"] is None


def test_a2c_reproduction_check_is_exact():
    import torch

    cls = load("closed_loop_sessions")
    x = {"w": torch.arange(4.0), "a": np.array([1.0, np.nan]), "q": [(np.arange(2), 3)], "t": 1.5}
    y = {"w": torch.arange(4.0), "a": np.array([1.0, np.nan]), "q": [(np.arange(2), 3)], "t": 1.5}
    assert cls.same(x, y)
    y["a"] = np.array([np.nextafter(1.0, 2.0), np.nan])
    assert not cls.same(x, y)
    assert not cls.same(x, x | {"w": torch.arange(4.0).double()})
    assert not cls.same(x, {k: v for k, v in x.items() if k != "t"})


def test_gate_a2c_needs_every_condition_day0_included():
    cls = load("closed_loop_sessions")
    seeds = list(range(40))

    def tab(full_by_cond):
        by, fulls = {}, {}
        for cond, k in full_by_cond.items():
            for arm in ("refit60", "recal"):
                f = {s: s < (k if arm == "refit60" else 36) for s in seeds}
                fulls[("s32", cond, arm)] = f
                by[("s32", cond, arm)] = {"full": sum(f.values()), "n": len(f)}
        return by, fulls

    ok = {c: 35 for c in cls.CONDITIONS}
    assert cls.gate_a2c(*tab(ok), 40)["pass"]
    assert not cls.gate_a2c(*tab(ok | {"day0": 33}), 40)["pass"]
    assert not cls.gate_a2c(*tab({c: 40 for c in cls.AGED}), 40)["pass"]
    g = cls.gate_a2c(*tab(ok | {"newdish": 38}), 40)
    assert g["per_condition"]["newdish"]["only_refit60_full"] == [36, 37]
    assert g["per_condition"]["newdish"]["only_recal_full"] == []


def _takeover_dump(rng, radial=True, n=3000):
    gy, gx = np.mgrid[0:16, 0:16]
    exy = np.c_[gx.ravel() * 100.0 - 750, gy.ravel() * 100.0 - 750].astype(np.float32)
    pos = np.c_[rng.uniform(-800, 800, (n, 2)), np.zeros(n)].astype(np.float32)
    pre, post = rng.integers(0, n, 40 * n), rng.integers(0, n, 40 * n)
    keep = (pre != post) & (np.linalg.norm(pos[pre, :2] - pos[post, :2], axis=1) < 300)
    pre, post = pre[keep].astype(np.int32), post[keep].astype(np.int32)
    v, r = pos[post, :2] - pos[pre, :2], pos[pre, :2] - exy[136]
    cos = (v * r).sum(1) / np.maximum(np.linalg.norm(v, axis=1) * np.linalg.norm(r, axis=1), 1e-9)
    w0 = np.full(len(pre), 1.0, np.float32)
    w1 = w0 + (0.5 * cos if radial else 0) + rng.normal(0, 0.05, len(pre)).astype(np.float32)
    pt, pc, st, sc = [], [], [], []
    t = 0.0
    while t < 4000.0:
        e = 136 if rng.random() < 0.5 else 155
        pt.append(t), pc.append(e)
        d = np.linalg.norm(exy - exy[e], axis=1)
        for ch in np.flatnonzero(rng.random(256) < 0.9):
            st.append(t + 1 + d[ch] / 50.0), sc.append(ch)
        for ch in np.flatnonzero(d < 300):
            st.extend([t + 2 + d[ch] / 50.0, t + 3 + d[ch] / 50.0]), sc.extend([ch, ch])
        t += 60.0
    return {"syn_exc": np.ones(len(pre), bool), "excitatory": np.ones(n, bool), "pre": pre, "post": post, "pos": pos,
            "w_start": w0, "w_end": w1.astype(np.float32), "electrode_xy": exy, "spike_t_ms": np.array(st),
            "spike_ch": np.array(sc, np.int16), "pulse_t_ms": np.array(pt), "pulse_ch": np.array(pc, np.int16),
            "t_start_ms": np.array(0.0), "t_end_ms": np.array(4000.0)}


def test_takeover_reading_finds_a_planted_direction_and_only_there():
    TR = load("takeover_rerun")
    rng = np.random.default_rng(1)
    d = _takeover_dump(rng)
    res, maps = TR.analyse_arm(d, 136, 155, minute_s=1.0)
    assert res["winner"]["z"] > 10 and res["winner"]["score"] > res["null"]["p95"]
    assert res["winner"]["score"] > res["loser"]["score"]
    flat, _ = TR.analyse_arm(_takeover_dump(np.random.default_rng(2), radial=False), 136, 155, minute_s=1.0)
    assert abs(flat["winner"]["z"]) < 3
    c, n_el = TR.field_cosine(maps["latency"][0, 0], maps["weights"], 100.0)
    assert n_el > 100 and c > 0.5
    assert min(res["decode_all"]) > 0.9 and min(res["local_area"]) > 0.5
    rd = TR.reading({"takeover_0": res, "control_0": flat})
    assert rd["per_culture"]["0"]["confirmed"] and not rd["confirmed"]
    for k in ("plain", "within"):
        m = res["after_run"][k]
        assert m["rank_of_winner"] <= 3 and m["peak_dist_to_winner_um"] <= 150 and m["corr_with_dist_to_winner"] < -0.5
    assert res["after_run"]["within"]["winner"] > 10 * res["after_run"]["within"]["winner_se"]
    assert abs(flat["after_run"]["within"]["winner"]) < 3 * flat["after_run"]["within"]["winner_se"]


def test_burst_spread_recovers_planted_waves_on_wagenaars_layout():
    BS = load("burst_spread")
    xy = BS.wagenaar_xy()
    assert np.isnan(xy[14]).all() and np.isfinite(np.delete(xy, 14, 0)).all()
    assert tuple(xy[23]) == (200.0, 0.0) and tuple(xy[53]) == (1200.0, 1400.0)
    ok = np.flatnonzero(np.isfinite(xy).all(1))
    P, centre, rng = xy[ok], xy[ok].mean(0), np.random.default_rng(0)
    noise = rng.normal(0, 1.0, len(ok))
    plane = BS.classify(P, P[:, 0] / 50.0 + noise, centre, rng)
    assert plane["class"] == "plane" and abs(plane["speed_plane_mm_s"] - 50) < 5
    src = BS.classify(P, np.linalg.norm(P - P[7], axis=1) / 100.0 + noise, centre, rng)
    assert src["class"] == "source" and abs(src["speed_source_mm_s"] - 100) < 15
    assert np.hypot(*(np.array(src["site"]) - P[7])) <= 200
    shuffled = [BS.classify(P, rng.permutation(P[:, 0] / 50.0), centre, rng)["class"] for _ in range(20)]
    assert shuffled.count("complex") >= 15


def test_burst_truth_v2_finds_the_wave_start_despite_early_background_spikes():
    BS = load("burst_spread")
    rng = np.random.default_rng(0)
    n, dt_ms = 20000, 0.5
    pos = np.c_[rng.uniform(-2000, 2000, (n, 2)), np.zeros(n)].astype(np.float32)
    start = np.array([300.0, -200.0])
    d = np.linalg.norm(pos[:, :2] - start, axis=1)
    tw = 1.0 + d / 100.0 / 1000.0
    ts = np.concatenate([tw + rng.normal(0, 0.002, n), tw + 0.005 + rng.normal(0, 0.002, n),
                         rng.uniform(0.85, 1.1, n // 4)])
    ids = np.concatenate([np.arange(n), np.arange(n), rng.integers(0, n, n // 4)])
    o = np.argsort(ts, kind="stable")
    z = {"dt_ms": np.array(dt_ms), "n_step": np.round(ts[o] * 1000 / dt_ms).astype(np.int64), "n_id": ids[o],
         "pos": pos}
    gy, gx = np.mgrid[0:8, 0:8]
    exy = np.c_[gx.ravel() * 200.0 - 700, gy.ravel() * 200.0 - 700]
    (tr,) = BS.truth_v2(z, [{"start_s": 1.0, "end_s": 1.05}], exy)
    assert tr["inside"] and np.hypot(*(np.array(tr["site"]) - start)) <= 150
    assert tr["class"] == "source" and 70 <= tr["speed_source_mm_s"] <= 140


def test_burst_spread_per_culture_skips_recordings_without_bursts():
    BS = load("burst_spread")
    full = {"n": 4, "class_share": {"source": 0.5, "plane": 0.25, "rotation": 0.25, "complex": 0.0},
            "speed_source_mm_s_median": 40.0, "top_start_share": 0.25, "starts_for_80pct": 3}
    per = {"a": {"culture": "1-1", "summary": full}, "b": {"culture": "1-1", "summary": {"n": 0}},
           "c": {"culture": "2-1", "summary": {"n": 0}}}
    pc = BS.per_culture(per)
    assert list(pc) == ["1-1"] and pc["1-1"]["speed"] == 40.0 and pc["1-1"]["source"] == 0.5


def test_burst_onsets_from_burstlets_and_from_smoothed_rates():
    BS = load("burst_spread")
    t = np.concatenate([1.0 + d + np.arange(6) * 0.005 for d in (0.0, 0.02, 0.04)])
    ch = np.repeat([0, 1, 2], 6)
    burst = (1.0, 1.065, {0, 1, 2})
    bl = [(1.0 + d, 1.025 + d, c) for c, d in zip((0, 1, 2), (0.0, 0.02, 0.04))]
    on0 = BS.onsets(t, ch, burst, bl, 0)
    assert np.allclose([on0[c] for c in (0, 1, 2)], [0, 20, 40])
    on5 = BS.onsets(t, ch, burst, bl, 5)
    assert np.allclose(np.diff([on5[c] for c in (0, 1, 2)]), [20, 20], atol=1.01)


def weak_row(seed, scale, rate=1.0, shift=0.0, minutes=10, cross=0.5, homeo=0.0, rule="additive"):
    r = drift_row(seed, scale, homeo, minutes, shift, rule=rule)
    g = np.array(r["gain_60s"]) + (cross - 0.5) * (1 - np.eye(2))
    return r | {"gain_60s": g.tolist(), "rate_ratio_60s": [1.05] * (minutes - 3) + [1.05 * rate] * 3}


def test_weak_synapse_variants_scale_count_weights_and_cap_together():
    WS = load("weak_synapses")
    o = WS.overrides("s400")
    assert o["synapses_per_neuron"] == 400.0 and o["length_um"] == 225.0 and o["delay_buckets"] == 16
    assert np.isclose(o["w_exc"] * 4, 2.2) and np.isclose(o["w_inh"] * 4, -6.0) and np.isclose(o["w_max"] * 4, 10.0)
    assert set(WS.overrides("s190")) == {"synapses_per_neuron", "w_exc", "w_inh", "w_max"}


def test_weak_synapse_gate_needs_calm_kept_and_separate_cultures():
    WS = load("weak_synapses")
    ok = [weak_row(s, x) for s in range(5) for x in (0.0, 1.0)]
    g = WS.drift_gate(ok)
    assert g["passed"] == 5 and g["pass"]
    hot = [weak_row(s, x, rate=3.0 if x and s < 3 else 1.0) for s in range(5) for x in (0.0, 1.0)]
    g = WS.drift_gate(hot)
    assert g["passed"] == 2 and not g["pass"] and g["per_culture"]["0"]["calm_ratio_last3"] == 3.0
    moved = [weak_row(s, x, shift=5.0 if x and s < 3 else 0.0) for s in range(5) for x in (0.0, 1.0)]
    g = WS.drift_gate(moved)
    assert g["passed"] == 2 and not g["per_culture"]["0"]["pathways_kept"]
    mixed = [weak_row(s, x, cross=1.5) for s in range(5) for x in (0.0, 1.0)]
    assert WS.drift_gate(mixed)["passed"] == 0
    missing = [r for r in ok if not (r["seed"] in (0, 1, 2) and r["scale"])]
    assert WS.drift_gate(missing)["passed"] == 2
    short = [weak_row(s, x, minutes=2) for s in range(5) for x in (0.0, 1.0)]
    assert WS.drift_gate(short)["passed"] == 0
    other = ok + [weak_row(s, 1.0, rate=5.0, homeo=1e-5) for s in range(5)] + [
        weak_row(s, 1.0, rate=5.0, rule="multiplicative") for s in range(5)]
    assert WS.drift_gate(other)["passed"] == 5


def test_scorecard_jobs_keep_their_names_unless_the_culture_changes():
    RS = load("realism_scorecard")
    sz = {"warm_s": 10.0, "record_s": 600.0, "evoked": True, "evoked_reps": 25, "smoke": False}
    assert RS.job_name("live", 0, sz) == "live_s0_ed5a2d31"
    assert RS.job_name("live", 0, sz | {"tag": "_s190"}) == "live_s0_ed5a2d31"
    assert RS.job_name("live", 0, sz | {"culture": {"w_exc": 1.1}}) != "live_s0_ed5a2d31"


def test_configure_returns_none_without_two_eligible_pairs():
    k = 6
    first = np.full((k, k), 0.5)
    np.fill_diagonal(first, 0.0)
    cand, rate = np.arange(10, 10 + k), np.arange(k, 0, -1.0)
    assert CP.configure(cand, rate, first, np.ones(k)) is None
    cfg = CP.configure(cand, rate, first, np.zeros(k))
    assert len(set(cfg["enc"] + cfg["dec"])) == 4


DD = load("day_drift")


def test_finalspark_column_names_are_read_as_text():
    assert load("finalspark_data")._names(b"(lp0\nVa1\np1\naVa2\np2\naVd1\np3\na.") == ["a1", "a2", "d1"]
    assert load("finalspark_data")._names(b"(lp0\nVmax_voltage_uv\np1\na.") == ["max_voltage_uv"]


def test_day_rates_count_only_usable_time_and_clean_events():
    S = DD.S
    t0 = 1_000_000 * S
    day0 = t0 + np.arange(0, 86400, 1.0) * S
    day1 = t0 + 86400 * S + np.arange(0, 86400, 0.5) * S
    stim = t0 + 86400 * S + 3600 * S * 12
    art = stim + np.arange(5) * S // 1000
    t = np.r_[day0, day1, art].astype(np.int64)
    amp = np.r_[np.full(len(day0) + len(day1), -40.0), np.full(5, -2000.0)]
    o = np.argsort(t, kind="stable")
    dr = DD.day_rates(t[o], np.zeros(len(t), np.int64), amp[o], np.array([stim], np.int64))
    assert dr["n_days"] == 2 and dr["valid"].all()
    assert dr["use_s"][0] == 86400 and dr["use_s"][1] == 86400 - 71 * 60
    assert abs(dr["rate"][0, 0] - 1.0) < 1e-9 and abs(dr["rate"][1, 0] - 2.0) < 1e-3


def test_lag_changes_and_the_reading():
    rate = np.zeros((4, 32))
    rate[:, 0] = [1.0, 2.0, 2.0, 0.5]
    rate[:, 8:16] = 0.05
    ch = DD.lag_changes(rate, np.ones(4, bool), (1,))
    assert ch["1"]["electrode"]["n"] == 3 and ch["1"]["electrode"]["median"] == 1.0
    assert ch["1"]["electrode"]["signed_median"] == 0.0
    assert ch["1"]["group"]["n"] == 3
    real = {"spont": {L: {"electrode": {"n": 50, "p25": 0.4, "median": 0.8, "p75": 1.2},
                          "group": {"n": 50, "p25": 0.4, "median": 0.8, "p75": 1.2}} for L in ("1", "3", "7")},
            "evoked": {"classes": {c: {"electrode": {"n": 30, "p25": 0.3, "median": 0.5, "p75": 0.9},
                                       "group": {"n": 3, "p25": 0.3, "median": 0.5, "p75": 0.9}}
                                   for c in ("1d", "7d")}}}
    gentle = {"n": 20, "median": 0.1}
    model = {"spont": {L: {"electrode": gentle, "group": gentle} for L in ("1", "3", "7")},
             "evoked": {d: {"electrode": {"n": 20, "median": 0.5}, "group": gentle} for d in ("1", "7")}}
    c = DD.compare(real, model)
    assert c["verdicts"]["spont_electrode"] == "too gentle" and c["verdicts"]["evoked_electrode"] == "in range"
    assert c["decision"].startswith("part 2")
    for L in ("1", "3", "7"):
        model["spont"][L] = {"electrode": {"n": 20, "median": 0.8}, "group": {"n": 5, "median": 0.8}}
    model["spont"]["7"]["electrode"] = gentle
    c = DD.compare(real, model)
    assert c["verdicts"]["spont_electrode"] == "in range" and c["decision"].startswith("aging.py")


def test_evoked_changes_use_shared_settings_and_lag_classes():
    S = DD.S
    resp = lambda x: {"all": x, "odd": x, "even": x}  # noqa: E731
    base = np.zeros(32)
    base[:4] = 2.0
    sw = [{"t_first": 0, "delivered": True, "settings": {(k,): resp(base) for k in range(12)}},
          {"t_first": 86400 * S, "delivered": True, "settings": {(k,): resp(base * 0.5) for k in range(12)}},
          {"t_first": 7 * 86400 * S, "delivered": False, "settings": {(k,): resp(base) for k in range(12)}}]
    ev = DD.evoked_changes(sw, 0)
    assert len(ev["pairs"]) == 1 and ev["pairs"][0]["lag_days"] == 1.0
    assert ev["classes"]["1d"]["electrode"]["median"] == 1.0 and ev["classes"]["7d"]["electrode"]["n"] == 0
    assert ev["classes"]["1d"]["group"]["n"] == 1 and ev["noise_floor_electrode"]["median"] == 0.0


def test_real_pathways_cycles_pairs_and_reading():
    RP = load("real_pathways")
    local = np.tile(np.repeat(np.arange(8), 40), 6)
    cyc = RP.cycles_of(local)
    assert cyc.max() == 5 and (np.bincount(cyc) == 320).all()
    pairs = [(0, 3), (1, 4), (2, 5)]
    rng = np.random.default_rng(0)
    d = np.zeros((len(local), 32))
    for s in range(8):
        k = local == s
        d[k, 8 + (s + 1) % 8] = rng.normal(1.5, 1.0, k.sum())
    t = RP.pair_tests(d, local, cyc, pairs, [1])
    assert t["n"] == 24 and t["power"] and t["share_moved"] <= 0.25
    d2 = d.copy()
    d2[cyc >= 3] *= 2.0
    t2 = RP.pair_tests(d2, local, cyc, pairs, [1])
    assert t2["n"] == 24 and t2["share_moved"] == 1.0 and t2["null_share"] <= 0.25
    assert RP.reading(t2) == "real pathways drift"
    assert RP.reading(t | {"share_moved": 0.1, "null_share": 0.05}) == "real pathways hold over ~5 minutes"
    assert RP.reading(t | {"power": False}).startswith("inconclusive")
    assert RP.reading(RP.pair_tests(d, local, cyc, pairs[:2], [1])).startswith("inconclusive")
    assert RP.pair_tests(d, local, cyc, pairs, [0])["n"] == 0


def test_real_pathways_series_found_and_read():
    RP = load("real_pathways")
    S, MS = RP.FD.S, RP.FD.MS
    blocks = [np.arange(80) * 300 * MS + k * 1800 * S for k in range(3)]
    fast = 10 * 3600 * S + np.arange(300) * 10 * MS
    t = np.r_[np.concatenate(blocks), fast]
    ev = {"t": t, "n": np.ones(len(t), int), "mask": np.r_[np.full(240, 1 << 8), np.full(300, 1 << 9)],
          "setting": [("a",)] * len(t)}
    found = RP.find_series(ev, t)
    assert len(found) == 1 and found[0]["electrode"] == 8 and found[0]["block"].max() == 2
    rng = np.random.default_rng(1)
    blk = found[0]["block"]
    d = np.zeros((240, 32))
    d[:, 9] = rng.normal(1.5, 1.0, 240)
    d[:, 10] = rng.normal(1.0, 1.0, 240)
    pre = np.ones((240, 32))
    t1 = RP.series_test(d, pre, blk, 8)
    assert t1["responding"] == 2 and t1["power"] and t1["reading"].startswith("the pathways hold")
    d2 = d.copy()
    d2[blk == 2] *= 2.0
    assert RP.series_test(d2, pre, blk, 8)["reading"] == "they drift up (potentiation)"


def test_organoid_blocks_and_group_days():
    OS = load("organoid_scorecard")
    g = (np.arange(8) - 3.5) * 200.0
    xy = np.array([(x, y) for y in g for x in g if not (abs(x) == 700 and abs(y) == 700)])
    blocks = OS.blocks_of(xy)
    assert len(xy) == 60 and len(blocks) == 62 and all(len(set(b)) == 8 for b in blocks)
    w = {"rate_hz_median": 1.0, "burst_rate_per_min": 1.0, "burst_duration_ms_median": 500.0, "ibi_cv": 1.0,
         "spikes_in_bursts": 0.3, "rate_hz_mean": 1.0, "ibi_s_median": 10.0, "recruitment_median": 0.5}
    rows = [w | {"group": 1, "day": 0, "n_active": 4}] * 6 + [w | {"group": 2, "day": 0, "n_active": 2}] * 6
    rows += [w | {"group": 1, "day": 1, "n_active": 5}] * 5
    gd = OS.group_days(rows)
    assert [(x["group"], x["day"]) for x in gd] == [(1, 0)]


def test_organoid_map_measures_find_a_planted_pathway():
    OS = load("organoid_scorecard")
    block = [10, 11, 12, 13, 18, 19, 20, 21]
    stim_t = np.arange(8 * 40) * 200.0 + 1000.0
    stim_in = np.repeat(np.arange(8), 40)
    k = stim_in == 2
    e_t = stim_t[k] + 20.0
    e_ch = np.full(k.sum(), block[5])
    spont = (np.array([1.0, 2.0]), np.array([block[0], block[1]]), 10.0)
    m = OS.map_measures(e_t, e_ch, stim_t, stim_in, block, spont)
    assert m["responding"] == 1 and m["median_responding_gain"] == 1.0
    assert m["strongest_input_per_output"][5] == 2 and m["excess_pct"] == 0.0


def test_day_drift_doses_interpolate_and_flag_unreachable_targets():
    pt = lambda x, y: {"shift": x, "evoked_electrode_abs": y, "evoked_electrode_signed": -y,  # noqa: E731
                       "evoked_culture": -y, "spont_culture": -2 * y}
    pts = [pt(0.0, 0.1), pt(-1.0, 0.3), pt(-2.0, 0.7), pt(1.0, 0.2), pt(2.0, 0.25)]
    d = DD.dose_for(pts, -1, 0.5)
    assert d["reached"] and abs(d["shift"] + 1.5) < 1e-9 and abs(d["spont_culture"] + 1.0) < 1e-9
    up = DD.dose_for(pts, 1, 0.5)
    assert not up["reached"] and up["shift"] == 2.0
    assert DD.dose_for(pts, -1, 0.05)["shift"] == 0.0
    assert DD.dose_for([], 1, 0.5) == {"shift": None, "reached": False}


def test_a2d_sessions_are_named_by_their_shift_and_a2_names_stay():
    cls = load("closed_loop_sessions")
    sz = {"data": "outputs/probe/teacher_data_20k.pkl", "a1": "outputs/closed_loop_vestibular_affine",
          "recal_steps": 3000, "seconds": 20.0}
    assert cls.session_stem("s32", "day1", sz) == "s32_day1_c9438b40"
    assert cls.A2_CONDS == ["day0", "day1", "day3", "day7", "newdish"] and set(cls.A2D_CONDS) <= set(cls.CONDITIONS)
    a, b = cls.session_stem("s32", "day7_down", sz), cls.session_stem("s32", "day7", sz)
    assert a.startswith("s32_day7_down_") and a.split("_")[-1] != b.split("_")[-1]
    o = Path("out")
    assert cls.episode_file(o, "s32", "day1", "stale", 9200, sz).name == cls.episode_file(
        o, "s32", "day1", "stale", 9200, sz).name
    by = {("s32", c, arm): {"full": f, "n": 40} for c in ["day0"] + cls.A2D_CONDS for arm, f in
          (("refit60", 36), ("stale", 30 if "7" in c else 38))}
    rate0 = [10.0] * 4
    sessions = {"s32_day0": {"replay_rate_per_channel": rate0},
                "s32_day7_down": {"replay_rate_per_channel": [5.0] * 4}}
    gate = cls.gate_a2d(by, 40, sessions)
    assert gate["pass"] and gate["complete"] and gate["tested"]
    assert gate["per_condition"]["day7_down"]["evoked_change"] == 1.0
    by[("s32", "day7_stress", "refit60")]["full"] = 20
    assert not cls.gate_a2d(by, 40, sessions)["pass"]


def test_organoid_reading_without_responding_pathways_is_not_like_real():
    OS = load("organoid_scorecard")
    real = {"responding_share": [0.2, 0.3], "median_responding_gain": [1.4, 1.4], "excess_pct": [5.2, 2.5]}
    model = [{"responding_share": 0.0, "median_responding_gain": None, "excess_pct": 15.0}] * 5
    r = OS.like_real(model, real)
    assert r["median_responding_gain"] == {"model_median": None, "band": [0.7, 2.8], "like_real": False}
    assert not r["responding_share"]["like_real"] and not r["excess_pct"]["like_real"]
    assert r["excess_pct"]["band"][1] == 10.4


def test_organoid_map_measures_split_gains_by_pulse_strength():
    OS = load("organoid_scorecard")
    block = list(range(8))
    stim_t = np.arange(8 * 40) * 200.0 + 1000.0
    stim_in = np.repeat(np.arange(8), 40)
    amp = np.tile([2.0, 4.0], 8 * 20)
    k2, k4 = (stim_in == 2) & (amp == 2.0), (stim_in == 2) & (amp == 4.0)
    e_t = np.sort(np.r_[stim_t[k2] + 20.0, stim_t[k4] + 20.0, stim_t[k4] + 30.0])
    e_ch = np.full(len(e_t), 5)
    m = OS.map_measures(e_t, e_ch, stim_t, stim_in, block, None, stim_group=amp)
    assert m["median_responding_gain_by_group"] == {"2.0": 1.0, "4.0": 2.0}
    assert "median_responding_gain_by_group" not in OS.map_measures(e_t, e_ch, stim_t, stim_in, block, None)


def test_tum_reader_windows_and_a_planted_recording(tmp_path):
    import h5py

    PDT = load("public_data_targets")
    assert PDT.tum_windows(400.0) == [(0.0, 400.0)]
    assert PDT.tum_windows(1800.0) == [(0.0, 600.0), (600.0, 1200.0), (1200.0, 1800.0)]
    indiv = tmp_path / "indiv"
    indiv.mkdir()
    rng = np.random.default_rng(0)
    with h5py.File(indiv / "fs999-org0.mat", "w") as f:
        refs = []
        for c in range(8):
            t = np.sort(np.r_[rng.uniform(0, 600, 1200), np.repeat(np.arange(10, 600, 60.0), 20)
                              + np.tile(np.linspace(0, 0.3, 20), 10)])
            refs.append(f.create_dataset(f"c{c}", data=t[None, :]).ref)
        f.create_dataset("spike_times", data=np.array(refs, dtype=h5py.ref_dtype)[:, None])
        f.create_dataset("metadata/recording_duration", data=np.array([[600.0]]))
    t, e, dur = PDT.tum_record(indiv / "fs999-org0.mat")
    assert dur == 600.0 and len(t) == 8 * 1400 and (np.diff(t) >= 0).all() and set(e) == set(range(8))
    res = PDT.analyze_tum(indiv)
    assert res["kept"] == 1 and res["mea_ids"] == ["fs999"]
    assert abs(res["targets"]["rate_hz_median"]["median"] - 1400 / 600) < 0.01
    assert res["targets"]["burst_rate_per_min"]["median"] == 1.0


def test_fit_space_maps_the_unit_cube_onto_its_ranges():
    F = load("fit_organoid")
    lo, hi, mid = F.params_of(np.zeros(len(F.SPACE))), F.params_of(np.ones(len(F.SPACE))), F.params_of(
        np.full(len(F.SPACE), 0.5))
    for name, a, b, log in F.SPACE:
        assert np.isclose(lo[name], a, atol=0.5) and np.isclose(hi[name], b, atol=0.5)
        want = np.sqrt(a * b) if log else (a + b) / 2
        assert np.isclose(mid[name], want, rtol=1e-4, atol=0.5)
    assert isinstance(mid["n_neurons"], int)
    culture, mea = F.configs_of(mid)
    assert "k_pc" not in culture and mea["stim_current"] == mid["k_pc"] * F.MAX_PC
    a, b = F.screen_points(16), F.screen_points(16)
    assert np.array_equal(a, b) and a.shape == (16, len(F.SPACE)) and 0 <= a.min() and a.max() < 1


def _fit_refs(F):
    fit = {k: {"median": m, "p5_p95": [lo, hi]} for k, m, lo, hi in (
        ("rate_hz_median", 1.6, 0.4, 4.6), ("burst_rate_per_min", 1.0, 0.0, 5.0),
        ("burst_duration_ms_median", 870.0, 300.0, 2400.0), ("ibi_cv", 1.1, 0.6, 2.6),
        ("spikes_in_bursts", 0.46, 0.02, 0.6))}
    evoked_real = {"responding_share": [0.2, 0.3], "median_responding_gain": [1.4, 1.4], "excess_pct": [5.0, 3.0]}
    ref = F.evoked_reference(evoked_real, {"2.0": 1.0, "4.0": 1.2})
    return fit, evoked_real, ref


def test_fit_loss_is_zero_at_the_real_centres_and_charges_missing_measures():
    F = load("fit_organoid")
    fit, _, ref = _fit_refs(F)
    well = {k: v["median"] for k, v in fit.items()} | {"responding_share": ref["share"][0],
                                                       "median_responding_gain": ref["gain"][0],
                                                       "excess_pct": ref["excess"][0], "dose_ratio": ref["dose_ratio"]}
    assert F.loss([well] * 4, fit, ref)["loss"] < 1e-6
    off = F.loss([well | {"rate_hz_median": 16.0}] * 4, fit, ref)
    assert off["spont_terms"]["rate_hz_median"] > 0.5 and off["loss"] > 0.1
    gone = F.loss([{k: v for k, v in well.items() if k != "ibi_cv"}] * 4, fit, ref)
    assert gone["spont_terms"]["ibi_cv"] == F.MISSING
    assert F.scored({"rejected": "too fast"}, fit, ref)["loss"] == F.REJECTED_LOSS


def test_fit_gate_needs_enough_seeds_evoked_like_real_and_held_out_range():
    F = load("fit_organoid")
    fit, evoked_real, ref = _fit_refs(F)
    good = {k: v["median"] for k, v in fit.items()} | {"responding_share": 0.25, "median_responding_gain": 1.4,
                                                       "excess_pct": 3.0}
    bad = good | {"rate_hz_median": 20.0, "burst_rate_per_min": 30.0}
    runs = [{"seed": s, "wells": [good] * 4} for s in range(5)]
    assert F.gate_f3(runs, fit, fit, evoked_real)["pass"]
    assert not F.gate_f3(runs[:4], fit, fit, evoked_real)["tested"]
    three_bad = [{"seed": s, "wells": [bad] * 4} for s in range(3)] + runs[3:]
    assert not F.gate_f3(three_bad, fit, fit, evoked_real)["pass"]
    silent = [{"seed": s, "wells": [good | {"responding_share": 0.0}] * 4} for s in range(5)]
    assert not F.gate_f3(silent, fit, fit, evoked_real)["pass"]
    narrow = {k: {"median": v["median"], "p5_p95": [v["p5_p95"][1] + 1, v["p5_p95"][1] + 2]} for k, v in fit.items()}
    assert not F.gate_f3(runs, fit, narrow, evoked_real)["pass"]


def test_fit_refine_is_deterministic_and_stays_in_the_cube():
    F = load("fit_organoid")
    pts = F.screen_points(32)
    losses = np.arange(32.0)[::-1]
    a = F.refine(pts, losses, 48, 8, 0.2, seed=7)
    assert np.array_equal(a, F.refine(pts, losses, 48, 8, 0.2, seed=7))
    assert a.shape == (48, len(F.SPACE)) and a.min() >= 0 and a.max() <= 1
    nearest = np.argmin(((a[:, None] - pts[None]) ** 2).sum(-1), 1)
    assert np.isin(nearest, np.argsort(losses)[:8]).mean() > 0.7


def test_refit_space_widens_three_edges_and_holds_every_f3_setting():
    F, R = load("fit_organoid"), load("refit_organoid")
    old = {n: (lo, hi) for n, lo, hi, _ in F.SPACE}
    for n, lo, hi, _ in R.SPACE:
        assert (lo, hi) == R.WIDER.get(n, old[n]) and lo <= old[n][0] and hi >= old[n][1]
    rng = np.random.default_rng(0)
    for u in rng.random((20, len(F.SPACE))):
        x = R.unit_of(F.params_of(u))
        assert x.min() >= -1e-9 and x.max() <= 1 + 1e-9
        p = R.params_of(x)
        assert all(np.isclose(p[k], v, rtol=1e-4, atol=0.5) for k, v in F.params_of(u).items())
    assert [R.SPACE[i][0] for i in R.ALL_DIMS if i not in R.CULTURE_DIMS] == list(F.MEA_KEYS)


def test_refit_loss_from_measures_equals_the_f3_loss():
    F, R = load("fit_organoid"), load("refit_organoid")
    fit, _, ref = _fit_refs(F)
    wells = [{"rate_hz_median": 3.1, "burst_rate_per_min": 0.95, "burst_duration_ms_median": 335.0, "ibi_cv": 0.67,
              "spikes_in_bursts": 0.68, "responding_share": 0.107, "median_responding_gain": 1.66, "excess_pct": 4.9,
              "dose_ratio": 1.07},
             {"rate_hz_median": 0.9, "burst_rate_per_min": 4.0, "burst_duration_ms_median": 1500.0, "ibi_cv": 2.0,
              "spikes_in_bursts": 0.1, "responding_share": 0.5, "median_responding_gain": 0.8, "excess_pct": -1.0,
              "dose_ratio": 0.6}]
    for w in wells:
        row = {"wells": [w]}
        m = {k: np.array([R.measure_of(row, k)]) for k in R.SPONT + R.EVOKED}
        assert np.isclose(R.loss_from(m, fit, ref)[0], F.loss([w], fit, ref)["loss"], atol=1e-4)
    quiet = {k: np.array([R.measure_of({"wells": [wells[0]]}, k)]) for k in R.SPONT + R.EVOKED}
    quiet["burst_rate_per_min"] = np.array([np.log(0.0 + R.SHIFT["burst_rate_per_min"])])
    quiet["responding_share"] = np.array([np.log(0.0 + R.SHIFT["responding_share"])])
    spont, ev = R.loss_parts(quiet, fit, ref)
    assert spont[0] > 2 * F.MISSING / 5 and ev[0] > 2 * F.MISSING / 4


def test_refit_gp_learns_a_planted_function_and_ignores_an_unused_input():
    R = load("refit_organoid")
    rng = np.random.default_rng(1)
    X = rng.random((120, 3))
    y = np.sin(4 * X[:, 0]) + 0.5 * X[:, 1] + 0.02 * rng.standard_normal(120)
    gp = R.GP(X, y, [0, 1, 2], steps=300)
    U = rng.random((50, 3))
    mean, _ = gp.posterior(U, joint=False)
    pred = (gp.mu + gp.sd * mean).numpy()
    assert np.sqrt(np.mean((pred - (np.sin(4 * U[:, 0]) + 0.5 * U[:, 1])) ** 2)) < 0.1
    assert gp.ell[2] > 3 * gp.ell[0]
    import torch

    s = gp.sample(U, 400, torch.Generator().manual_seed(0), joint=True)
    assert s.shape == (400, 50) and np.allclose(s.mean(0), pred, atol=0.1)


def test_refit_gate_needs_the_f3_gate_all_five_quads_and_a_lower_loss():
    F, R = load("fit_organoid"), load("refit_organoid")
    fit, evoked_real, ref = _fit_refs(F)
    good = {k: v["median"] for k, v in fit.items()} | {"responding_share": 0.25, "median_responding_gain": 1.4,
                                                       "excess_pct": 3.0, "dose_ratio": 1.2}
    quad = {"enc": [0, 1], "dec": [2, 3]}

    def runs(well, quads):
        return [{"seed": s, "wells": [well] * 4, "quads": quads} for s in range(5)]

    assert R.gate_f3b(runs(good, [quad] * 3 + [None]), fit, fit, evoked_real, ref, 0.5)["pass"]
    assert not R.gate_f3b(runs(good, [quad] * 2 + [None] * 2), fit, fit, evoked_real, ref, 0.5)["pass"]
    assert not R.gate_f3b(runs(good, [quad] * 4), fit, fit, evoked_real, ref, 0.0)["pass"]
    four = good | {"spikes_in_bursts": 0.9}
    r = R.gate_f3b(runs(four, [quad] * 4), fit, fit, evoked_real, ref, 0.5)
    assert r["f3_gate"]["pass"] and r["all5_runs"] == 0 and not r["pass"]


def test_refit_proposals_are_spaced_in_the_cube_and_one_leaves_the_best_family():
    F, R = load("fit_organoid"), load("refit_organoid")
    fit, _, ref = _fit_refs(F)
    rng = np.random.default_rng(2)
    rows = []
    for u in rng.random((60, len(R.SPACE))):
        d = np.linalg.norm(u - 0.5)
        w = {k: v["median"] * (1 + d) for k, v in fit.items()} | {
            "responding_share": 0.25 * (1 + d), "median_responding_gain": 1.4, "excess_pct": 3.0, "dose_ratio": 1.2}
        rows.append({"params": R.params_of(u), "wells": [w], "electrode_hz": 2.0})
    st = R.SMOKE | dict(per_round=4, explore=1)
    models = R.fit_models(rows, 40, {})
    pts = R.propose(models, rows, st, 0, fit, ref)
    assert pts.shape == (4, len(R.SPACE)) and pts.min() >= 0 and pts.max() <= 1
    gaps = [np.linalg.norm(a - b) for i, a in enumerate(pts) for b in pts[i + 1:]]
    assert min(gaps) >= st["spacing"]
    assert np.array_equal(pts, R.propose(models, rows, st, 0, fit, ref))
    seen = np.array([R.unit_of(r["params"]) for r in rows])
    best = seen[np.argmin(np.linalg.norm(seen - 0.5, axis=1))]
    assert np.linalg.norm((pts[-1] - best)[R.CULTURE_DIMS]) >= st["family"]


def test_drift_arms_switch_brakes_off_low_and_respect_the_rules():
    D = load("drift_organoid")
    lo = D.arm_of(np.zeros(len(D.SPACE)))
    assert lo["rule"] == "pair" and all(lo[k] == 0.0 for k in D.SWITCHED) and lo["multiplicative"] is False
    hi = D.arm_of(np.ones(len(D.SPACE)))
    assert hi["rule"] == "reversed" and hi["multiplicative"] is False and hi["bcm_tau_ms"] == 0.0
    assert np.isclose(hi["het_beta"], 1e-1) and np.isclose(hi["fast_a"], 1e-1) and np.isclose(hi["stdp_scale"], 1.0)
    u = np.ones(len(D.SPACE))
    u[0] = 0.5
    mid = D.arm_of(u)
    assert mid["rule"] == "triplet" and mid["fast_a"] == 0.0 and mid["multiplicative"] is True
    u[D.SWITCHED.index("het_beta") + 3] = D.OFF
    assert np.isclose(D.arm_of(u)["het_beta"], 1e-5)


def test_drift_rules_are_built_from_the_arm():
    import torch

    from biocompute.culture.network import OrganoidCulture, make_config
    from biocompute.culture.plasticity import STDP, Heterosynaptic, IntrinsicHomeostasis, TransmitterInduced

    D = load("drift_organoid")
    c = OrganoidCulture(make_config("cpu_2k", n_neurons=300, synapses_per_neuron=20, radius_um=400))
    targets = torch.full((c.n,), 2.0)
    assert D.make_rules(D.OFF_ARM, c, targets) is None
    arm = {"rule": "reversed", "stdp_scale": 0.5, "multiplicative": False, "bcm_tau_ms": 0.0, "scaling_eta": 0.0,
           "het_beta": 1e-3, "ti_delta": 1e-4, "ih_eta": 1e-4, "istdp_eta": 0.01, "fast_a": 0.02}
    ch = D.make_rules(arm, c, targets)
    kinds = [type(r) for r in ch.rules]
    assert kinds == [STDP, Heterosynaptic, TransmitterInduced, IntrinsicHomeostasis]
    s = ch.rules[0]
    k = 0.5 * c.cfg.w_exc / c.cfg.w_max
    assert s.reversed and np.isclose(s.a_plus, 0.0042 * k) and np.isclose(s.a_minus, 0.0052 * k)
    assert s.istdp_ie_only and s.w_max_inh == D.W_MAX_INH and s.fast_a == 0.02
    assert torch.equal(ch.rules[3]._targets, targets)


def test_drift_gains_per_minute_from_planted_responses():
    D = load("drift_organoid")
    times = np.arange(240) * 500.0 + 1000.0
    ks = np.arange(240) % 2
    T = np.sort(np.r_[times[ks == 0] + 20.0, times[ks == 1] + 25.0, times[ks == 1] + 30.0])
    CH = np.where(np.isin(T, times[ks == 0] + 20.0), 5, 6)
    g = D.minute_gains(T, CH, times, ks, [5, 6], 1000.0, 60000.0, 2)
    assert np.array_equal(g[0], [[1.0, 0.0], [0.0, 2.0]]) and np.array_equal(g[1], g[0])


def test_drift_quad_choice_takes_the_cleanest_specific_pairs():
    D = load("drift_organoid")
    G = np.full((8, 8), 0.05)
    SE = np.full((8, 8), 0.01)
    G[1, 4], G[3, 6], G[1, 6], G[3, 4] = 2.0, 1.5, 0.08, 0.09
    G[0, :] = 1.5
    G[0, 7] = 3.0
    q = D.choose_quad(G, SE)
    assert sorted([tuple(x) for x in zip(q["enc"], q["dec"])]) == [(1, 4), (3, 6)]
    assert q["own"] == [2.0, 1.5] or q["own"] == [1.5, 2.0]
    G[1, 6] = 1.2
    assert D.choose_quad(G, SE) is None


def _drift_org(gains, rates):
    return {"gain_60s": gains, "rate_ratio_60s": rates}


def test_drift_organoid_reading_catches_takeover_rates_and_muting():
    D = load("drift_organoid")
    rng = np.random.default_rng(0)
    base = np.array([[2.0, 0.2], [0.2, 2.0]])
    off = _drift_org((base + 0.05 * rng.standard_normal((10, 2, 2))).tolist(), [1.0] * 10)
    steady = _drift_org((base + 0.05 * rng.standard_normal((10, 2, 2))).tolist(), [1.1] * 10)
    r = D.organoid_reading(steady, off)
    assert r["pass"] and r["moved"] <= 1 and D.organoid_loss(steady, off) < 0.5
    take = np.array([base + [[0, 0.4 * m], [0, 0]] for m in range(10)])
    rt = D.organoid_reading(_drift_org(take.tolist(), [1.1] * 10), off)
    assert not rt["pass"] and not rt["separate"]
    bursty = D.organoid_reading(_drift_org(steady["gain_60s"], [0.4, 1.7] * 5), off)
    assert bursty["pass"] and bursty["blocks"] == [1.05] and bursty["minutes_in_band"] == 0
    hot = D.organoid_reading(_drift_org(steady["gain_60s"], [1.1] * 6 + [2.5] * 4), off)
    assert not hot["pass"] and not hot["in_band"] and hot["minutes_in_band"] == 6
    hour = np.ones(60)
    hour[20:30] = 1.6
    long_gains = np.tile(base, (60, 1, 1)) + 0.05 * rng.standard_normal((60, 2, 2))
    rh = D.organoid_reading(_drift_org(long_gains.tolist(), hour.tolist()), off)
    assert len(rh["blocks"]) == 6 and not rh["in_band"]
    assert D.organoid_reading(_drift_org(long_gains.tolist(), [1.0] * 60), off)["in_band"]
    mute = np.array([base * (1 - 0.09 * m) for m in range(10)])
    rm = D.organoid_reading(_drift_org(mute.tolist(), [1.0] * 10), off)
    assert not rm["pass"] and not rm["kept"]
    assert D.organoid_loss(_drift_org(take.tolist(), [1.1] * 10), off) > D.organoid_loss(steady, off)


def test_drift_arm_summary_needs_enough_passing_eligible_organoids():
    D = load("drift_organoid")
    base = np.array([[2.0, 0.2], [0.2, 2.0]])
    rng = np.random.default_rng(1)
    org = lambda: _drift_org((base + 0.05 * rng.standard_normal((10, 2, 2))).tolist(), [1.0] * 10)  # noqa: E731
    quad = {"enc": [0, 1], "dec": [2, 3]}
    offs = {s: {"organoids": [org() for _ in range(4)]} for s in (0, 1)}
    maps = {s: {"quads": [quad] * 4} for s in (0, 1)}
    good = {s: {"organoids": [org() for _ in range(4)]} for s in (0, 1)}
    res = D.arm_summary(good, offs, maps)
    assert res["eligible"] == 8 and res["passing"] == 8 and res["pass"]
    run = {0: good[0], 1: {"runaway": "x", "organoids": good[1]["organoids"]}}
    r2 = D.arm_summary(run, offs, maps)
    assert r2["passing"] == 4 and not r2["pass"] and r2["loss"] > 10
    maps1 = {0: maps[0], 1: {"quads": [None] * 4}}
    assert D.arm_summary(good, offs, maps1)["eligible"] == 4


def test_drift_model_is_the_first_in_order_with_enough_eligible_organoids():
    D = load("drift_organoid")
    assert D.MODELS == ("r059_04", "gen3_002", "gen3_014")
    assert D.choose_model({"a": {"eligible": 4}, "b": {"eligible": 5}, "c": {"eligible": 8}}) == "b"
    assert D.choose_model({"a": {"eligible": 4}, "b": {"eligible": 0}}) is None
    base = np.array([[2.0, 0.2], [0.2, 2.0]])
    org = lambda rates: _drift_org(np.tile(base, (10, 1, 1)).tolist(), rates)  # noqa: E731
    quad = {"enc": [0, 1], "dec": [2, 3]}
    maps = {0: {"quads": [quad, quad, None, quad], "rest_hz_per_organoid": [2.0] * 4}}
    offs = {0: {"organoids": [org([1.0] * 10), org([1.6] * 10), org([1.0] * 10), org([0.5, 1.6] * 5)]}}
    c = D.model_check(maps, offs)
    ran = {0: {"organoids": [o | {"runaway": True} for o in offs[0]["organoids"]]}}
    assert D.model_check(maps, ran)["in_band"] == 0 and D.model_check(maps, ran)["eligible"] == 0
    assert (c["quads"], c["in_band"], c["eligible"]) == (3, 2, 2)
    assert [c["organoids"][f"0:{w}"]["eligible"] for w in range(4)] == [True, False, False, True]


def test_drift_candidates_are_the_stored_settings():
    import json

    D = load("drift_organoid")
    got = D.candidates(False)
    refit = {c["name"]: c["params"] for c in json.loads(D.REFIT.read_text())["confirmed"]}
    fit = {c["name"]: c["params"] for c in json.loads(D.FIT.read_text())["confirmed"]}
    assert [n for n, _ in got] == list(D.MODELS)
    assert [p for _, p in got] == [refit["r059_04"], fit["gen3_002"], fit["gen3_014"]]


def test_drift_cfp_strength_finds_a_planted_coupling_only():
    D = load("drift_organoid")
    rng = np.random.default_rng(2)
    ti = np.sort(rng.uniform(0, 300000, 600))
    tj = np.sort(np.r_[ti + 5.0 + rng.normal(0, 1, len(ti)), rng.uniform(0, 300000, 300)])
    m, present = D.cfp_strength(ti, tj)
    assert present and m > 0.1
    tk = np.sort(rng.uniform(0, 300000, 600))
    assert not D.cfp_strength(ti, tk)[1]
    assert D.cfp_strength(ti[:5], tj) == (0.0, False)


def test_drift_connectivity_change_and_t1_reading():
    D = load("drift_organoid")
    rng = np.random.default_rng(3)
    M = np.abs(1.0 + 0.05 * rng.standard_normal((8, 56)))
    P = np.ones((8, 56), bool)
    site = np.zeros(56, bool)
    site[:14] = True
    quiet = D.connectivity_change(M, P, site)
    assert quiet["persisting"] == 56 and quiet["frac_changed"] < 0.2 and abs(quiet["signed_change"]) < 0.05
    M2 = M.copy()
    M2[4:, :14] *= 3.0
    loud = D.connectivity_change(M2, P, site)
    assert loud["frac_site"] > 0.9 and loud["signed_change"] > 0.3
    assert D.connectivity_change(M, np.zeros((8, 56), bool), site) is None
    ok = D.t1_reading([quiet] * 4, [quiet] * 4)
    assert ok["tested"] and ok["pass"]
    bad = D.t1_reading([loud] * 4, [quiet] * 4)
    assert bad["tested"] and not bad["pass"] and bad["signed_change"] > 0.3
    assert not D.t1_reading([None], [quiet])["tested"]


def test_drift_t3_ratio_compares_the_first_minute_with_the_rest():
    D = load("drift_organoid")
    g = np.array([[[3.0, 0.1], [0.1, 3.0]]] + [[[1.5, 0.1], [0.1, 1.5]]] * 9)
    assert D.t3_ratio({"gain_60s": g.tolist()}) == 2.0
    assert D.t3_ratio({"gain_60s": g[:2].tolist()}) is None


def _planted_counts(groups, n_bins=6000, seed=0, n_ch=8):
    rng = np.random.default_rng(seed)
    c = rng.poisson(0.1, (n_ch, n_bins)).astype(float)
    for g in groups:
        c[g] += rng.poisson(3.0, n_bins) * (rng.random(n_bins) < 0.1)
    return c


def test_structure_finds_planted_groups_and_the_whole_organoid():
    so = load("structure_organoid")
    dist = so.pair_dist(so.FS_XY)
    two = so.structure(_planted_counts([[0, 1, 2], [4, 5, 6]]), dist)
    assert two["groups"] == 2 and two["largest"] == 3 and not two["whole"] and two["neighbours"] == 2
    assert two["within"] > 0.7 and abs(two["between"]) < 0.1
    one = so.structure(_planted_counts([list(range(8))]), dist)
    assert one["groups"] == 1 and one["whole"] and one["between"] is None
    none = so.structure(_planted_counts([]), dist)
    assert none["groups"] == 0 and none["largest"] == 1
    split = so.structure(_planted_counts([[1, 6]]), dist)
    assert split["groups"] == 1 and split["neighbours"] == 0
    silent = _planted_counts([[0, 1, 2]])
    silent[3:] = 0
    assert set(so.structure(silent, dist)) == {"live"}
    s_ = so.summary([two, one, none, {"live": 2}])
    assert (s_["organoids"], s_["too_few_live"], s_["with_groups"], s_["with_two_or_more"], s_["one_whole"]) == (3, 1, 2, 1, 1)


def test_finalspark_positions_are_the_published_ones():
    so = load("structure_organoid")
    d = so.pair_dist(so.FS_XY)
    assert [round(d[a, b]) for a, b in ((1, 2), (2, 5), (5, 6), (3, 4), (0, 7), (1, 6), (0, 2))] == [200] * 5 + [600, 200]
    assert so.is_connected([0, 1, 2], d) and not so.is_connected([1, 6], d)


def test_replies_split_near_from_far_and_wires_are_judged_on_the_other_half():
    so = load("structure_organoid")
    d = so.pair_dist(so.FS_XY)
    src = np.repeat(np.arange(8), 40)
    rng = np.random.default_rng(1)
    local = rng.poisson(0.2, (320, 8)).astype(float)
    for s_ in range(8):
        for r in range(8):
            if r != s_ and d[s_, r] < 250:
                local[src == s_, r] += 1.0
    G, SE, n = so.gain_map(local - 0.2, src)
    rep = so.replies(G, SE, n >= 2, d)
    assert rep["near"] > 0.9 and abs(rep["far"]) < 0.2 and rep["near_share"] == 1.0
    two_wires = rng.poisson(0.1, (320, 8)).astype(float)
    two_wires[src == 0, 2] += 1.5
    two_wires[src == 4, 5] += 1.5
    w = so.held_out_wires(two_wires, src)
    assert w["found"] == 2 and w["passed"] == 2 and w["keeps"] and w["own"] > 1.0 and w["cross"] < 0.3
    mixed = np.ones((320, 8)) + rng.poisson(0.2, (320, 8))
    assert so.held_out_wires(mixed, src)["keeps"] is False


def test_structure_arms_change_only_what_they_name():
    so = load("structure_organoid")
    base = {"k_pc": 0.25, "stim_length_um": 95.0, "length_um": 250.0}
    assert so.params_for("base", base) == base
    assert so.params_for("reach40_x2", base) == {"k_pc": 0.5, "stim_length_um": 40.0, "length_um": 250.0}
    assert so.params_for("g5_l05_reach40_x2", base)["groups"] == 5
    assert len(so.ARMS) == 16 and base["k_pc"] == 0.25
    assert not set(so.ARMS) & set(so.SECOND) and set(so.FIRST_KEPT) <= set(so.ARMS)
    assert so.params_for("g3_l01_reach55_x2", base) == base | {"groups": 3, "group_link": 0.01, "stim_length_um": 55.0, "k_pc": 0.5}
    strict = so.strict_replies({"replies": {"200": {"near": 0.5, "far": -0.2}, "1000": {"near": 0.5, "far": 0.04}, "x": {"near": 0.2, "far": 0.0}}})
    assert strict == {"200": False, "1000": True, "x": False}


def test_structure_reading_compares_an_arm_with_the_base():
    so = load("structure_organoid")
    targets = {k: {"median": 1.0, "p5_p95": [0.5, 2.0]} for k in so.F.GATED}

    def row(groups, hz=1.0, far=0.0):
        st = {"live": 8, "groups": groups, "largest": 4, "whole": groups == 0, "neighbours": groups, "within": 0.7,
              "between": 0.02, "pairs": {"d": [200.0, 400.0], "r": [0.7, 0.0]}}
        rep = {"near": 0.8, "mid": 0.4, "far": far, "far_share": 0.0, "responding": 0.2}
        wire = {"found": 2, "passed": 2, "keeps": True, "own": 1.5, "cross": 0.1}
        return {"name": "x", "structure": [dict(st)] * 4, "replies": {"200": [rep] * 4, "1000": [rep] * 4},
                "wires": {"200": [wire] * 4, "1000": [wire] * 4}, "electrode_hz": hz,
                "wells": [{k: 1.0 for k in so.F.GATED}] * 4, "rejected": None}

    base = so.arm_reading([row(0), row(0)], None, targets)
    good = so.arm_reading([row(2), row(2)], base, targets)
    assert set(good["passes"]) == {"groups", "replies", "wires", "calm"}
    assert "groups" not in so.arm_reading([row(0), row(0)], base, targets)["passes"]
    assert "replies" not in so.arm_reading([row(2, far=0.5), row(2, far=0.5)], base, targets)["passes"]
    assert "calm" not in so.arm_reading([row(2, hz=3.0), row(2, hz=3.0)], base, targets)["passes"]
    assert so.arm_reading([row(2) | {"rejected": "rate"}, row(2)], base, targets)["passes"] == []


def test_reply_fade_changes_one_setting_and_reads_windows_by_group():
    rf = load("reply_fade")
    base = {"k_pc": 0.25, "w_inh": -10.0, "stf_tau_ms": 600.0}
    assert rf.params_for("base", base) == base | {"groups": 3, "group_link": 0.0}
    assert rf.params_for("pulse_x2", base)["k_pc"] == 0.5 and rf.params_for("inhibition_half", base)["w_inh"] == -5.0
    assert rf.params_for("order_reversed", base) == rf.params_for("base", base)
    lab = np.zeros((4, 8), int)
    lab[:, 4:] = 1
    st_t = np.arange(24.0) * 1000.0 + 1000.0
    st_in = np.repeat(np.arange(8), 3)
    T = np.concatenate([st_t + 20.0, st_t + 100.0])
    CH = np.concatenate([st_in, st_in])
    o = np.argsort(T, kind="stable")
    out = rf.group_replies(T[o], CH[o] * 0 + 1, st_t, st_in, lab)
    assert out["same_main"] > 0 and out["cross_main"] > 0
    only = rf.group_replies(st_t + 20.0, np.zeros(24, int) + 1, st_t, st_in, lab)
    assert only["same_early"] == 0.0 and only["same_main"] > 0.0 and only["same_late"] == 0.0


def test_reply_fade_electrode_groups_and_isolation():
    rf = load("reply_fade")

    class P:
        pass

    dev = P()
    dev.culture, dev.mea = P(), P()
    import torch

    n = 400
    g = torch.Generator().manual_seed(0)
    pos = torch.rand(n, 3, generator=g) * 200 - 100
    dev.culture.cfg = P()
    dev.culture.cfg.n_neurons, dev.culture.cfg.wells = n, 1
    dev.culture.pos, dev.culture.group = pos, (pos[:, 0] > 0).long()
    dev.mea.channels_per_well = 2
    dev.mea.xy = np.array([[-50.0, 0.0], [50.0, 0.0]])
    dev.mea.drive3, dev.mea.detect3 = torch.ones(1, 2, n), torch.ones(1, 2, n)
    lab = rf.SO.electrode_groups(dev, 60.0)
    assert lab.tolist() == [[0, 1]]
    rf.isolate_electrodes(dev, lab)
    assert float(dev.mea.drive3[0, 0][dev.culture.group == 1].sum()) == 0.0
    assert float(dev.mea.drive3[0, 1][dev.culture.group == 1].sum()) > 0.0


def test_structure_replies_by_group_and_wire_kinds():
    so = load("structure_organoid")
    lab = np.array([0, 0, 0, 0, 1, 1, 1, -1])
    dist = so.pair_dist(so.FS_XY)
    G = np.where(lab[:, None] == lab[None, :], 1.5, 0.05)
    by = so.replies_by_group(G, lab, dist)
    assert all(abs(v[0] / v[1] - 1.5) < 1e-9 for k, v in by.items() if k.startswith("same") and v[1])
    assert all(abs(v[0] / v[1] - 0.05) < 1e-9 for k, v in by.items() if k.startswith("cross") and v[1])
    assert sum(v[1] for v in by.values()) == 7 * 6
    pooled = so.pooled_replies([by, by])
    assert abs(pooled["same_near"] - 1.5) < 1e-9
    SE = np.full((8, 8), 0.01)
    kinds = so.wire_kinds(np.where(lab[:, None] == lab[None, :], 1.5, 0.0), SE, lab)
    assert kinds == ["same", "same"]


def test_structure_gap_arms_are_new_and_named_for_what_they_change():
    so = load("structure_organoid")
    assert not set(so.THIRD) & set(so.ARMS | so.SECOND)
    for name, change in so.THIRD.items():
        assert change["group_link"] == 0.0 and change["group_gap_um"] > 0
        assert set(change) <= {"groups", "group_link", "group_gap_um", "stim_length_um", "w_inh"}
        got = so.params_for(name, {"k_pc": 1.0, "w_inh": -10.0, "stim_length_um": 95.0})
        assert got["group_gap_um"] == change["group_gap_um"]
        assert got["w_inh"] == -10.0 * change.get("w_inh", 1.0)


def test_structure_reach_inhibition_arms_cover_the_grid_and_reuse_stored_references():
    so = load("structure_organoid")
    assert not set(so.FOURTH) & set(so.ARMS | so.SECOND | so.THIRD)
    grid = {(c["stim_length_um"], c["w_inh"]) for c in so.FOURTH.values()}
    assert grid == {(r, i) for r in (50.0, 60.0, 70.0) for i in (0.7, 0.85)}
    for name, change in so.FOURTH.items():
        assert change["groups"] == 3 and change["group_link"] == 0.0 and change["group_gap_um"] == 100.0
        got = so.params_for(name, {"k_pc": 1.0, "w_inh": -10.0, "stim_length_um": 95.0})
        assert got["stim_length_um"] == change["stim_length_um"] and abs(got["w_inh"] + 10.0 * change["w_inh"]) < 1e-9
    arms, smoke, out = so.SETS["fourth"]
    assert set(arms) - set(so.FOURTH) <= set(so.ARMS) | set(so.THIRD) and smoke in so.FOURTH and out == "structure4.json"
    assert len({v[2] for v in so.SETS.values()}) == len(so.SETS)


def test_structure_axon_arms_route_the_pulse_setting_to_the_electrodes():
    import torch

    from biocompute.culture.network import make_config
    from biocompute.device import SimulatedBiocomputer
    from biocompute.mea.electrodes import make_mea_config

    so, F = load("structure_organoid"), load("fit_organoid")
    assert not set(so.FIFTH) & set(so.ARMS | so.SECOND | so.THIRD | so.FOURTH)
    assert {(c["axon_reach_um"], c.get("w_inh", 1.0)) for c in so.FIFTH.values()} == {(r, i) for r in (10.0, 15.0, 30.0) for i in (1.0, 0.85)}
    arms, smoke, out = so.SETS["fifth"]
    assert smoke in so.FIFTH and out == "structure5.json" and set(arms) - set(so.FIFTH) <= set(so.ARMS) | set(so.THIRD) | set(so.FOURTH)
    base = {"k_pc": 0.25, "stim_length_um": 90.0, "w_inh": -10.0, "groups": 3}
    assert F.configs_of(base) == ({"w_inh": -10.0, "groups": 3}, {"stim_current": 200.0, "stim_length_um": 90.0})
    culture, mea = F.configs_of(so.params_for("g3_l0_axon15", base))
    assert "stim_mode" not in culture and mea["stim_mode"] == "axon" and mea["axon_reach_um"] == 15.0
    dev = SimulatedBiocomputer(make_config("fs_organoid", n_neurons=900, synapses_per_neuron=30, device="cpu", seed=2,
                                           groups=3, group_link=0.0),
                               make_mea_config("fs8", seed=2, stim_mode="axon", axon_reach_um=30.0))
    lab = so.electrode_groups(dev)
    direct = so.direct_fired(dev, lab, 1.0)
    fired = dev.mea.axon_fired(torch.ones(32))
    for w in range(4):
        for e in range(8):
            if direct[w][e] is not None:
                assert sum(direct[w][e]) == int(fired[w, e].sum())
    reading = so.direct_reading([{"direct": direct}])
    assert reading["electrodes"] == int((lab >= 0).sum()) and so.direct_reading([{"direct": direct}, {}]) is None


def test_structure_trace_counts_each_pulse_and_leaves_the_run_unchanged():
    import numpy as np

    from biocompute.culture.network import make_config
    from biocompute.device import SimulatedBiocomputer
    from biocompute.mea.electrodes import make_mea_config

    so = load("structure_organoid")
    arms, smoke, out = so.SETS["trace"]
    assert arms == ["g3_l0", "g3_l0_axon15", "g3_l0_axon30"] and smoke in so.FIFTH and out == "trace.json"

    def build():
        return SimulatedBiocomputer(make_config("fs_organoid", n_neurons=900, synapses_per_neuron=30, device="cpu", seed=2,
                                                groups=3, group_link=0.0),
                                    make_mea_config("fs8", seed=2, stim_mode="axon", axon_reach_um=30.0, stim_current=224.0))

    a, b = build(), build()
    lab = so.electrode_groups(a)
    e = next(i for i in range(8) if lab[0, i] >= 0)
    f = next(i for i in range(8) if lab[0, i] >= 0 and lab[0, i] != lab[0, e])
    tr = so.Trace(a, lab, 10.0)
    for d in (a, b):
        d.step(50.0)
    tr.tail_from(a.last_raster)
    c, ix = a.culture, {k: i for i, k in enumerate(so.TRACE_FIELDS)}
    well = np.arange(c.n) // c.cfg.n_neurons
    grp, exc = c.group.numpy(), c.excitatory.numpy().astype(bool)
    for k, s_ in enumerate((e, e, f)):
        prev = a.last_raster.numpy().copy()
        x0, a0 = c.stp_x.numpy().copy(), c.i_adapt.numpy().copy()
        for d in (a, b):
            d.stimulate(np.array([8 * w + s_ for w in range(4)] * 2), np.array([0.0] * 4 + [10.0] * 4), np.ones(8))
        tr.before()
        ba = a.step(200.0)
        tr.after(200.0, s_, k)
        bb = b.step(200.0)
        assert np.array_equal(ba.channels, bb.channels) and np.array_equal(ba.times_ms, bb.times_ms)
        r = a.last_raster.numpy()
        row = next(x for x in tr.maps["200"] if x[ix["stim"]] == k and x[ix["well"]] == 0)
        g = lab[0, s_]
        own_e, own_i, other = (well == 0) & (grp == g) & exc, (well == 0) & (grp == g) & ~exc, (well == 0) & (grp != g)
        assert row[ix["group"]] == g and row[ix["run"]] == [0, 1, 0][k]
        assert row[ix["pre_E"]] == prev[-92:, own_e].sum() and row[ix["pre_other"]] == prev[-92:, other].sum()
        assert row[ix["direct_E"]] == r[[0, 20]][:, own_e].sum() and row[ix["direct_I"]] == r[[0, 20]][:, own_i].sum()
        early = np.r_[1:20, 21:28]
        assert row[ix["early_E"]] == r[early][:, own_e].sum() and row[ix["main_I"]] == r[28:120][:, own_i].sum()
        assert row[ix["main_other"]] == r[28:120][:, other].sum() and row[ix["late_E"]] == r[120:400][:, own_e].sum()
        fired = r[0] & own_e
        assert row[ix["fired_E"]] == fired.sum() > 0
        assert abs(row[ix["x_E"]] - x0[fired].mean()) < 1e-4 and abs(row[ix["adapt_E"]] - a0[fired].mean()) < 1e-4
    reading = so.trace_reading([{"trace": tr.result()}])
    assert {"first", "second"} <= set(reading["200"]) and reading["200"]["second"]["x_E"] < reading["200"]["first"]["x_E"]
    bins = lambda first, early, late: {"200": {"first": {"main_E": first, "early_E": early}, "6th on": {"main_E": late}}}  # noqa: E731
    soma = bins(10.0, 20.0, 5.0)
    assert [so.trace_verdict(bins(*x), soma) for x in ((8, 5, 2), (8, 5, 4), (2, 15, 0), (2, 5, 0))] == ["tires", "steady", "held down", "too weak"]
    assert so.trace_verdict(soma, bins(0.0, 20.0, 0.0)) == "void"
    stored = {"replies": [1], "wires": [2], "spikes_quiet": 3}
    assert so.replay_check(stored | {"trace": {}}, stored) == {"same": True, "keys": ["spikes_quiet", "replies", "wires"]}
    assert not so.replay_check(stored | {"wires": [9]}, stored)["same"] and so.replay_check(stored, None) is None


def test_structure_recovery_arms_change_only_the_synapses_and_trace_grouped_runs():
    so = load("structure_organoid")
    arms, smoke, out = so.SETS["recovery"]
    assert out == "recovery.json" and smoke in so.RECOVERY and set(arms) - set(so.RECOVERY) == {"base", "g3_l0", "g3_l0_axon15"}
    assert {(c["stp_tau_rec_ms"], c.get("stp_u")) for c in so.RECOVERY.values()} == {(800.0, None), (800.0, 0.25), (300.0, None), (300.0, 0.25)}
    base = {"k_pc": 0.25, "w_inh": -10.0, "stp_u": 0.5, "stp_tau_rec_ms": 2700.0}
    for n in so.RECOVERY:
        p = so.params_for(n, base)
        assert {k for k in p if p[k] != so.params_for("g3_l0_axon15", base).get(k)} <= {"stp_tau_rec_ms", "stp_u"}
    pz = dict(so.PROTO)
    assert so.proto_for("base", base, pz, True) is pz and so.proto_for("g3_l0", base, pz, False) is pz
    assert so.proto_for("g3_l0_axon15_rec300", base, pz, True) == pz | {"trace": True}


def test_structure_reach_arms_change_only_the_axon_reach():
    so = load("structure_organoid")
    arms, smoke, out = so.SETS["reach"]
    assert out == "reach.json" and smoke in so.REACH and set(arms) - set(so.REACH) == {"base", "g3_l0", "g3_l0_axon15_rec300"}
    assert sorted(c["axon_reach_um"] for c in so.REACH.values()) == [8.0, 10.0, 12.0]
    base = {"k_pc": 0.25, "w_inh": -10.0, "stp_u": 0.5, "stp_tau_rec_ms": 2700.0}
    ref = so.params_for("g3_l0_axon15_rec300", base)
    for n in so.REACH:
        p = so.params_for(n, base)
        assert set(p) == set(ref) and {k for k in p if p[k] != ref[k]} == {"axon_reach_um"}
    pz = dict(so.PROTO)
    assert so.proto_for("g3_l0_axon10_rec300", base, pz, True) == pz | {"trace": True}


def test_structure_excitation_arms_scale_only_excitation_and_fresh_seeds_are_new():
    so = load("structure_organoid")
    arms, smoke, out = so.SETS["excitation"]
    assert out == "excitation.json" and smoke in so.EXCITATION and set(arms) - set(so.EXCITATION) == {"base", "g3_l0", "g3_l0_axon12_rec300"}
    base = {"k_pc": 0.25, "w_inh": -10.0, "w_exc": 2.5, "stp_u": 0.5, "stp_tau_rec_ms": 2700.0}
    ref = so.params_for("g3_l0_axon12_rec300", base)
    assert sorted(so.params_for(n, base)["w_exc"] for n in so.EXCITATION) == [1.5, 2.0]
    for n in so.EXCITATION:
        p = so.params_for(n, base)
        assert set(p) == set(ref) and {k for k in p if p[k] != ref[k]} == {"w_exc"}
    f_arms, f_seeds = so.FRESH["excitation"]
    assert f_arms == ["g3_l0_axon12_rec300"] and not set(f_seeds) & set(so.SEEDS)


def test_structure_group_rule_pools_pairs_and_keeps_its_edges():
    so = load("structure_organoid")
    well = lambda same, cross: {"same_near": [same, 2], "same_far": [0.0, 0], "cross_near": [cross, 4]}  # noqa: E731
    row = lambda kinds: {"group_replies": {"200": [well(2.0, 0.8)], "1000": [well(3.0, 0.4)]}, "wire_kinds": {"200": kinds}}  # noqa: E731
    reading = {"wires": {"200": {"keeps": 4}}}
    r = so.group_rule([row([["same", "same"], None]), row([["same", "cross"]])], reading)
    assert r["same"] == {"200": 1.0, "1000": 1.5} and r["other"] == {"200": 0.2, "1000": 0.1}
    assert r["in_group_200"] == "3/4" and r["met"] == 5
    assert so.group_rule([row([["same", "cross"]])], {"wires": {"200": {"keeps": 3}}})["parts"] == {
        "other_200": True, "other_1000": True, "same_200": True, "wires_200": False, "in_group_200": False}
    real = {"same": {"150-300": [1.0, 2.0], "700-1500": [1.0, 2.0]}}
    assert so.strength(r, real) == {"ratio": {"200": 0.667, "1000": 1.0}, "real": True}
    assert not so.strength({"same": {"200": 1.0, "1000": 2.3}}, real)["real"]


def test_structure_fine_excitation_arms_scale_only_excitation_and_are_ruled():
    so = load("structure_organoid")
    arms, smoke, out = so.SETS["excitation_fine"]
    assert out == "excitation_fine.json" and smoke in so.FINE and "excitation_fine" in so.RULED and "excitation_fine" not in so.FRESH
    assert set(arms) - set(so.FINE) == {"base", "g3_l0", "g3_l0_axon12_rec300", "g3_l0_axon12_rec300_exc80"}
    base = {"k_pc": 0.25, "w_inh": -10.0, "w_exc": 2.0, "stp_u": 0.5, "stp_tau_rec_ms": 2700.0}
    ref = so.params_for("g3_l0_axon12_rec300", base)
    assert sorted(so.params_for(n, base)["w_exc"] for n in so.FINE) == [1.7, 1.8, 1.9]
    for n in so.FINE:
        p = so.params_for(n, base)
        assert set(p) == set(ref) and {k for k in p if p[k] != ref[k]} == {"w_exc"}


def test_structure_maps_carry_their_own_charge_and_old_keys_hold():
    so = load("structure_organoid")
    assert [so.map_key(m) for m in so.PROTO["maps"]] == ["200", "1000"]
    assert [so.map_key(m) for m in ((200.0, 38, 0.5), (1000.0, 20, 0.5), (200.0, 38, 0.25), (200.0, 38, 1.0))] == [
        "200@400", "1000@400", "200@200", "200@800"]
    well = {"same_near": [3.6, 2], "cross_near": [0.2, 4]}
    rows = [{"group_replies": {"200@400": [well], "1000@400": [well]}, "wire_kinds": {"200@400": [["same"]]}}]
    r = so.group_rule(rows, {"wires": {"200@400": {"keeps": 4}}}, keys=("200@400", "1000@400"))
    assert set(r["parts"]) == {"other_200@400", "other_1000@400", "same_200@400", "wires_200@400", "in_group_200@400"}
    assert r["same"] == {"200@400": 1.8, "1000@400": 1.8} and r["met"] == 5


def _grouped_targets():
    band = lambda a, b, c, d: {"150-300": [a, b], "700-1500": [c, d]}  # noqa: E731
    return {"replies": {"main": {"same": band(1.55, 2.09, 1.79, 1.93), "cross": band(0.04, 0.11, 0.04, 0.09)},
                        "low": {"same": band(1.03, 1.33, 0.58, 1.4)}, "high": {"same": band(0.92, 1.94, 0.89, 2.2)}},
            "excess_pct": [5.2, 2.45]}


def _grouped_row(G, params, spont, same, other, excess, keeps=True, kinds=("same", "same"), whole=False):
    well = lambda s, c: {"same_near": [2 * s, 2], "same_far": [0.0, 0], "cross_near": [4 * c, 4]}  # noqa: E731
    reps = {G.FAST: well(same[0], other[0]), G.SLOW: well(same[1], other[1]), G.LOW: well(same[2], 0.0), G.HIGH: well(same[3], 0.0),
            G.WIRE: well(2 * same[0], 0.0)}
    st = {"live": 8, "groups": 2, "largest": 8 if whole else 4, "whole": whole, "neighbours": 2, "within": 0.7, "between": 0.1,
          "pairs": {"d": [200.0], "r": [0.5]}}
    return {"params": params, "seed": 0, "rejected": None, "electrode_hz": 2.0, "wells": [spont] * 4,
            "group_replies": {k: [v] * 4 for k, v in reps.items()}, "wire_kinds": {G.WIRE: [list(kinds)] * 4},
            "wires": {G.WIRE: [{"keeps": keeps}] * 4}, "evoked": {"replay": [{"excess_pct": excess}] * 4}, "structure": [st] * 4,
            "replay_counts": {k: 100 for k in (G.FAST, G.SLOW, G.LOW, G.HIGH)}}


def test_refit_grouped_space_fixes_the_structure_and_round_trips():
    G, so = load("refit_grouped"), load("structure_organoid")
    rng = np.random.default_rng(0)
    for u in rng.random((20, len(G.SPACE))):
        p = G.params_of(u, {"w_exc": 9.0, "groups": 1, "n_neurons": 100})
        assert all(p[k] == v for k, v in G.FIXED.items()) and p["n_neurons"] == 100
        assert np.allclose(G.unit_of(p), u, atol=1e-5)
    base = {"k_pc": 0.25, "w_inh": -10.0, "w_exc": 2.0, "stp_u": 0.5, "stp_tau_rec_ms": 2700.0, "nmda_ratio": 0.2,
            "background_rate_hz": 2.0, "noise_std": 1.0, "stf_tau_ms": 0.0, "adapt_inc": 0.0, "tau_adapt_ms": 1000.0}
    ref = so.params_for(G.CONTROL, base)
    assert all(ref[k] == v for k, v in G.FIXED.items() if k in ref)
    u = G.unit_of(ref)
    assert u[4] == 0.5 and np.isclose(u[10], np.log(2) / np.log(8))
    assert (G.FAST, G.SLOW, G.LOW, G.HIGH, G.WIRE) == ("150-300@400", "700-1500@400", "150-300@200", "150-300@800", "200")
    assert G.PROTO["maps"] == ((200.0, 38),) and G.PROTO["amp"] == 1.0 and G.PROTO["quiet_s"] == so.PROTO["quiet_s"]
    assert G.PROTO["excess"] and G.PROTO["trace"] and "replay" not in G.PROTO
    assert G.SEARCH_SEEDS == (0, 1, 2, 3, 4) and set(G.STAGES["confirm_seeds"]).isdisjoint(range(5))
    assert not any(G.LOW in m or G.HIGH in m for m in G.MEASURES)


def test_refit_grouped_pretest_arms_change_only_what_they_name():
    G, so = load("refit_grouped"), load("structure_organoid")
    base = {"k_pc": 0.25, "w_inh": -10.0, "w_exc": 2.0, "stp_u": 0.5, "stp_tau_rec_ms": 2700.0, "background_rate_hz": 3.2,
            "nmda_ratio": 0.22}
    assert set(G.STORED) <= set(G.PRETEST) and set(G.SMOKE_PRETEST) <= set(G.PRETEST)
    assert G.pretest_params("exc100", base) == so.params_for(G.CONTROL, base)
    ref = G.pretest_params("exc90", base)
    assert ref == so.params_for(f"{G.CONTROL}_exc90", base) and ref["w_exc"] == 1.8
    changed = {a: {k for k in set(G.pretest_params(a, base)) | set(ref) if G.pretest_params(a, base).get(k) != ref.get(k)}
               for a in ("exc90_nmda45", "exc90_bg2", "exc90_tnmda300")}
    assert changed == {"exc90_nmda45": {"nmda_ratio"}, "exc90_bg2": {"background_rate_hz"}, "exc90_tnmda300": {"tau_nmda_ms"}}
    assert G.pretest_params("exc90_bg2", base)["background_rate_hz"] == 6.4
    jobs = G.pretest_jobs(base, {"x": 1}, {}, Path("out"), False)
    assert len(jobs) == 12 and len({j[0] for j in jobs.values()}) == 6 and all(j[0].startswith("p_") for j in jobs.values())
    assert len(G.pretest_jobs(base, {}, {}, Path("out"), True)) == 2
    old = {"spikes_quiet": 5, "electrode_hz": 1.0, "wells": [1], "structure": [2], "direct": [3],
           **{k: {"200": [k], "1000": [0]} for k in G.GUARD_MAP_KEYS}, "trace": {"maps": {"200": [[1]], "1000": [[2]]}}}
    new = old | {k: {"200": [k], "150-300@400": [9]} for k in G.GUARD_MAP_KEYS} | {"trace": {"maps": {"200": [[1]], "replay@400": []}}}
    assert G.repeats(new, old) and not G.repeats(new | {"wells": [2]}, old) and not G.repeats(new, None)
    assert not G.repeats(new | {"trace": {"maps": {"200": [[0]]}}}, old)
    for tag, name in (("", G.CONTROL), ("_exc90", f"{G.CONTROL}_exc90"), ("_exc80", f"{G.CONTROL}_exc80")):
        ref2 = so.params_for(name, base)
        for u in (5, 10):
            p = G.pretest_params(f"r3_u{u:02d}{tag}", base)
            assert {k for k in set(p) | set(ref2) if p.get(k) != ref2.get(k)} == {"stp_tau_rec_ms", "stp_u", "stf_tau_ms"}
            assert (p["stp_tau_rec_ms"], p["stp_u"], p["stf_tau_ms"]) == (3000.0, u / 100, 0.0)
    jobs2 = G.pretest_jobs(base, {"x": 1}, {}, Path("out"), False, 2)
    assert len(jobs2) == 14 and len({j[0] for j in jobs2.values()}) == 7 and jobs2[("exc100", 0)] == jobs[("exc100", 0)]
    assert len(G.pretest_jobs(base, {}, {}, Path("out"), True, 2)) == 2
    pz = {"replay": [[0, 400, None], [1, 200, 200], [1, 800, 1000]], "amp": 1.0}
    summ = G.proto_summary(pz)["replay"]
    assert summ["stimuli"] == 3 and summ["by_charge_pc"] == {"400": 1, "200": 1, "800": 1} and summ["span_s"] == 1.2
    assert "[" not in json.dumps(summ)


def test_structure_replay_runs_the_real_gaps_and_scores_like_the_real_side():
    from biocompute.culture.network import make_config
    from biocompute.device import SimulatedBiocomputer
    from biocompute.mea.electrodes import make_mea_config

    so = load("structure_organoid")

    def build():
        return SimulatedBiocomputer(make_config("fs_organoid", n_neurons=600, synapses_per_neuron=20, device="cpu", seed=3, groups=3,
                                                group_link=0.0),
                                    make_mea_config("fs8", seed=3, stim_mode="axon", axon_reach_um=30.0, stim_current=224.0))

    dev, seen = build(), build()
    events = [[0, 400, None], [1, 800, 1001], [1, 800, 2600], [2, 200, 700]]
    pz = {"replay": events, "replay_pause_s": 1.0, "replay_tail_ms": 300.0, "pulse_gap_ms": 10.0}

    class Quiet:
        def due(self):
            return False

    t0 = float(dev.culture.t_ms)
    T, CH, st_t, st_e, st_q, gap, after = so.run_replay(dev, pz, None, Quiet(), "test")
    tr = so.Trace(seen, so.electrode_groups(seen), 10.0)
    T2, CH2, *_ = so.run_replay(seen, pz | {"replay": events[:1] + [[0, 400, 200]] + events[1:]}, tr, Quiet(), "test")
    assert set(tr.maps) == {"replay@400", "replay@800", "replay@200"}
    runs = {(x[1], x[2]): x[4] for rows in tr.maps.values() for x in rows}
    assert runs[(1, 0)] in (0, 1) and runs[(2, 0)] == 0 and runs[(3, 0)] == 0 and runs[(4, 0)] == 0
    T3, CH3, *_ = so.run_replay(build(), pz | {"replay": events[:1] + [[0, 400, 200]] + events[1:]}, None, Quiet(), "test")
    assert np.array_equal(T2, T3) and np.array_equal(CH2, CH3)
    assert np.allclose(np.diff(st_t), [1001, 2600, 700]) and st_t[0] == t0 + 1000.0
    assert float(dev.culture.t_ms) == t0 + 1000.0 + 4301.0 + 300.0
    assert dev.pulses_delivered == 32 and list(st_e) == [0, 1, 1, 2] and list(st_q) == [400, 800, 800, 200]
    assert np.isinf(gap[0]) and list(gap[1:]) == [1001, 2600, 700] and list(after) == [1001, 2600, 700, 300]
    assert np.all(np.diff(T) >= 0) and len(T) == len(CH)
    rng = np.random.default_rng(0)
    n = 60
    e = np.repeat(np.arange(4), 15)
    gap = np.where(np.arange(n) % 3 == 0, 1000.0, 200.0)
    q = np.where(e == 3, 800, 400)
    d = rng.normal(0, 0.1, (n, 8))
    d[:, 1] += np.where(gap < 300, 2.0, 1.0)
    lab = np.array([[0, 0, 1, 1, 0, 1, -1, -1]] * 4)
    groups, counts = so.replay_replies([d] * 4, e, q, gap, np.full(n, 500.0), lab, np.full((8, 8), 200.0))
    assert counts == {"150-300@400": 30, "150-300@200": 0, "150-300@800": 10, "700-1500@400": 15, "700-1500@200": 0, "700-1500@800": 5}
    g = groups["150-300@400"][0]
    assert g["same_near"][1] == 6 and np.isclose(g["same_near"][0], 2.0, atol=0.3)
    assert groups["700-1500@800"][0]["same_near"][1] == 0 and groups["150-300@800"][0]["same_near"][1] == 2
    assert so.replies_by_group(np.ones((8, 8)), lab[0], np.full((8, 8), 200.0))["same_near"][1] == 12


def test_refit_grouped_rest_curve_counts_every_charge_but_bins_400pc(tmp_path):
    G, so = load("refit_grouped"), load("structure_organoid")
    s_ = so.since_last([0.0, 1.0, 5.0, 7.0], ["a", None, "a", "b"])
    assert np.isinf(s_[0]) and np.isinf(s_[1]) and s_[2] == 5.0 and np.isinf(s_[3])
    events = [[0, 400, None], [1, 400, 200], [0, 800, 250], [0, 400, 2000], [0, 400, 6000], [1, 400, 150], [1, 400, 120],
              [1, 400, 40]]
    f = so.TRACE_FIELDS

    def row(e, k, g, reply, x=1.0):
        r = [0] * len(f)
        r[0], r[1], r[3], r[f.index("main_E")], r[f.index("pre_E")], r[f.index("x_E")] = e, k, g, reply + 2, 2, x
        return r

    maps = {"replay@400": [row(0, 0, 0, 50), row(1, 1, 1, 70), row(0, 3, 0, 30, None), row(0, 4, 0, 40), row(1, 5, 1, 60),
                           row(1, 6, 1, 999), row(1, 7, 1, 10, 0.5)],
            "replay@800": [row(0, 2, 0, 500)]}
    rest = G.rest_curve([{"trace": {"maps": maps}}], events)
    assert rest["0-300"] == {"n": 1, "reply": 10.0, "ratio": 1.0, "store": 0.5}
    assert rest["1500-5000"] == {"n": 1, "reply": 30.0, "ratio": 3.0, "store": None}
    assert rest["5000-inf"] == {"n": 4, "reply": 55.0, "ratio": 5.5, "store": 1.0}
    assert rest["300-700"]["n"] == 0 and rest["300-700"]["reply"] is None
    (tmp_path / "jobs").mkdir()
    for i, extra in enumerate(({}, {"stp_tau_rec_ms": 3000.0})):
        (tmp_path / "jobs" / f"j{i}.json").write_text(json.dumps({"params": G.FIXED | {"w_exc": 2.0} | extra, "trace": {}}))
    rows = G.all_rows(tmp_path)
    assert len(rows) == 1 and rows[0]["params"]["stp_tau_rec_ms"] == 300.0 and "trace" not in rows[0]


def test_late_bursts_count_burst_sized_late_replies_not_direct_ones():
    so = load("structure_organoid")

    def burst(t0, n=10):
        return [(t0 + 10.0 * k, c) for c in range(4) for k in range(n)]

    def arrays(spikes):
        a = np.array(sorted(spikes))
        return a[:, 0], a[:, 1].astype(int)

    tq, cq = arrays([s for b in range(6) for s in burst(5000.0 + 10000.0 * b)])
    t, ch = arrays(burst(60.0) + burst(10060.0, 2) + burst(20020.0))
    r = so.late_bursts(t, ch, np.array([0.0, 10000.0, 20000.0]), (tq, cq, 60.0), (50.0, 300.0))
    assert r["threshold"] == 40.0 and r["late"] == [40, 8, 28] and 0.0 < r["random"] < 0.05
    assert r["span_ms"] == 250.0 and r["bins"][0] == [0, 16, 24, 0, 0] and r["bins"][2] == [12, 20, 8, 0, 0]
    assert so.late_bursts(t, ch, np.array([0.0]), (tq[tq < 40000], cq[tq < 40000], 60.0), (50.0, 300.0)) is None
    bins = [[36, 40, 0, 0, 0], [4, 8, 0, 0, 0], [0, 50, 0, 0, 0]]
    sh = so.ignition_shares({"threshold": 40.0, "random": 0.01, "late": [40, 8, 50], "span_ms": 250.0, "bins": bins},
                            np.array([80, 80, 450]), np.array([10000.0, 10000.0, 200.0]))
    assert sh["by_charge"] == {"80": {"rested": [1, 2], "short": [0, 0], "hit": [1, 6.25, 5.0, 0.0, 0.0, 0.0],
                                      "miss": [1, 0.694, 1.0, 0.0, 0.0, 0.0]},
                               "450": {"rested": [0, 0], "short": [1, 1], "hit": None, "miss": None}}


def test_group_screen_bursts_kicks_and_gate():
    GS = load("group_screen")
    x = np.zeros(8000, int)
    x[1000:1060] = 30
    x[3000:3020] = 30
    x[5000:5040] = 30
    x[5060:5100] = 30
    assert GS.pop_bursts(x, 1000) == [(1000, 1060), (5000, 5100)]
    quiet = np.zeros(60000, int)
    for k in range(6):
        quiet[5000 + 9000 * k: 5050 + 9000 * k] = 40
    kicks = np.zeros(24000, int)
    kicks[100:150] = 40
    kicks[8000:8010] = 100
    r = GS.well_reading(quiet, kicks, np.array([0, 8000, 16000]), [0.01, 0.08, 0.01], 1000, 0)
    assert r["scored"] and r["threshold"] == 2000.0 and r["spont_per_min"] == 6.0 and r["burst_ms"] == 50.0
    assert r["by_kick"]["0.01"]["hit"] == [1, 2] and r["by_kick"]["0.08"]["hit"] == [0, 1]
    assert r["by_kick"]["0.08"]["spikes_0_14"] == 1000 and r["by_kick"]["0.02"]["hit"] == [0, 0]
    assert r["by_kick"]["0.01"]["hit_rate_sum"] == [0.0, 0.0, 0.0, round(40 * 50 / 200 / (2000 / 250), 3), 0.0]
    assert not GS.well_reading(quiet[:20000], kicks, np.array([0]), [0.01], 1000, 0)["scored"]
    hits = {0.0025: 0, 0.005: 0, 0.01: 1, 0.02: 2, 0.04: 5, 0.08: 7}
    early = {0.0025: 1, 0.005: 1, 0.01: 1, 0.02: 1, 0.04: 2, 0.08: 2}
    well = {"part": "control", "scale": 1.0, "spont_per_min": 2.0, "burst_ms": 50.0, "peak_share_10ms": 0.4, "scored": True,
            "random": 0.01, "by_kick": {str(f): {"hit": [hits[f], 10], "rate_sum": [0, 10 * early[f], 0, 0, 0],
                                                 "hit_rate_sum": [0, 0, 0, 0, 1.5 * hits[f]], "spikes_0_14": 100} for f in GS.KICKS}}
    p = GS.pooled([well, well])
    assert p["passes"] and p["share"]["0.01"] == [2, 20, 0.1] and p["early_14_50"]["0.08"] == 2.0 and p["hold_300_1000"] == 1.5
    assert not GS.pooled([well, well | {"spont_per_min": 6.0}])["checks"]["spont"]
    assert not GS.pooled([well, well | {"scored": False}])["passes"]
    r = GS.reading([{"wells": [well, well | {"part": "ffi_3"}]}])
    assert r["passing"] == ["control@1.0", "ffi_3@1.0"] and r["control_fails_small"] is False and r["control"] == "control@1.0"
    low = well | {"scale": 0.9, "scored": False}
    hot = well | {"scale": 1.1, "by_kick": {**well["by_kick"], "0.01": {**well["by_kick"]["0.01"], "hit": [5, 10]}}}
    r = GS.reading([{"wells": [low, low, hot, hot]}])
    assert r["control"] == "control@1.1" and r["control_fails_small"] is True
    assert len(GS.schedule(GS.PROTO)) == 60 and sorted(set(GS.schedule(GS.PROTO))) == list(GS.KICKS)


def test_burst_rise_times_shapes_replies_and_dead_time():
    BR = load("burst_rise")
    s = 1000.0
    t = s + np.arange(200.0)
    r = BR.rise(BR.cum_times(t), [(s, s + 200.0)])
    assert r["n"] == 1 and r["rise_10_90_ms"] == [10.0] and r["lo_to_peak_ms"] == [10.0] and r["start_to_peak_ms"] == [5.0]
    assert r["duration_ms"] == [200.0] and len(r["shapes"]) == 1
    summ = BR.rise_summary([r, r])
    assert summ["bursts"] == 2 and summ["rise_10_90_ms"] == [10.0, 10.0, 10.0] and summ["shape_rise_10_90_ms"] == 10.0
    assert BR.rise(BR.cum_times(np.array([5000.0])), [(s, s + 200.0)])["n"] == 0
    per = np.zeros(3000, int)
    per[1000:1200] = 1
    assert BR.rise(BR.cum_counts(per), [(s, s + 200.0)])["rise_10_90_ms"] == [10.0]
    prof = BR.evoked(BR.cum_times(np.array([1015.0, 1025.0, 1125.0])), np.array([1000.0]), 2.0)
    assert prof.shape == (1, 100) and prof[0, 1] == prof[0, 2] == prof[0, 12] == 0.5 and prof.sum() == 1.5
    acc = {}
    BR.add_evoked(acc, np.vstack([prof, prof * 0]), np.array([80, 80]), np.array([True, False]))
    ev = BR.evoked_summary(acc)
    assert ev["80_hit"]["n"] == 1 and ev["80_hit"]["peak_after_ms"] == 120.0 and ev["80_hit"]["share_30_100"] == 0.0
    assert ev["80_miss"]["share_30_100"] is None
    td, cd = BR.dead_time(np.array([0.0, 1.0, 2.0, 3.5, 10.0, 1.0]), np.array([0, 0, 0, 0, 0, 1]), BR.DEAD | {"keep": 0.0})
    assert td.tolist() == [0.0, 3.5, 10.0, 1.0] and cd.tolist() == [0, 0, 0, 1]
    assert len(BR.dead_time(np.array([0.0, 1.0, 2.0]), np.array([0, 0, 0]), BR.DEAD | {"keep": 1.0})[0]) == 3


def test_burst_spread_onsets_lags_and_electrode_rises():
    BR, S = load("burst_rise"), load("structure_organoid")
    one = np.arange(100.0)
    t = np.concatenate([b + 20.0 * c + one for b in (10000.0, 30000.0, 50000.0) for c in range(8)])
    ch = np.concatenate([np.full(100, c) for _ in range(3) for c in range(8)])
    o = np.argsort(t, kind="stable")
    r = BR.spread(t[o], ch[o], 60.0, S.pair_dist(S.FS_XY))
    assert r["spans"] == [140.0] * 3 and len(r["lags"]) == 21 and len(r["parts"]) == 8
    summ = BR.spread_summary([r])
    assert summ["bursts"] == 3 and summ["onset_span_ms"] == [140.0, 140.0, 140.0]
    assert summ["lag_by_distance_um"]["0-250"][1] == 90.0 and summ["lag_by_distance_um"]["250-450"][1] == 80.0
    assert summ["lag_by_distance_um"]["450-1000"] is None and summ["channels_per_burst"] == [8.0, 8.0, 8.0]
    assert summ["pairs_by_distance_um"] == {"0-250": 6, "250-450": 15, "450-1000": 0}
    assert summ["electrode_rise"]["bursts"] == 24 and summ["electrode_rise"]["rise_10_90_ms"] == [10.0, 10.0, 10.0]
    side = lambda rise, span: {"electrode_rise": {"rise_10_90_ms": [0, rise, 0]}, "onset_span_ms": [0, span, 0]}  # noqa: E731
    rd = BR.spread_reading({"fs369": side(40.0, 140.0), "tum": side(15.0, 6.0)}, side(10.0, 3.0))
    assert rd["fs369"] == {"electrode_rise_x_model": 4.0, "onset_span_x_model": 28.0, "local": True, "spreads": True}
    assert rd["tum"] == {"electrode_rise_x_model": 1.5, "onset_span_x_model": 1.2, "local": False, "spreads": False}
    assert BR.model_xy().shape == (8, 2) and sorted(S.pair_dist(BR.model_xy()).ravel().round(1).tolist()) == sorted(
        S.pair_dist(S.FS_XY).ravel().round(1).tolist())


def test_burst_rise_thins_the_model_to_the_real_spikes_per_burst(tmp_path):
    BR = load("burst_rise")
    one = np.arange(0.0, 200.0, 2.0)
    t = np.concatenate([b + one for b in (10000.0, 30000.0, 50000.0) for _ in range(32)])
    ch = np.concatenate([np.full(len(one), c) for _ in range(3) for c in range(32)])
    o = np.argsort(t, kind="stable")
    np.savez(tmp_path / "x.npz", quiet_t_ms=t[o], quiet_ch=ch[o])
    keep, summ = BR.thinned([tmp_path / "x.npz"], 60.0, 400.0)
    assert keep == round(400 / 792, 4) and summ["bursts"] == 12 and summ["sources"] == 4 and 300 < summ["spikes"][1] < 500
    assert BR.thinned([tmp_path / "x.npz"], 60.0, 4000.0)[0] == 1.0


def test_slow_screen_climb_tail_pick_and_gate():
    GS = load("group_screen")
    quiet = np.zeros(60000, int)
    for k in range(6):
        quiet[5000 + 9000 * k: 5400 + 9000 * k] = 40
    out, bursts = GS.spont_reading(quiet, 1000, True)
    assert len(bursts) == 6 and out["climb_ms"] == [10.0] * 6 and out["shape_n"] == 6 and out["spont_per_min"] == 6.0
    sh = GS.shape_pooled([out, out])
    assert sh["climb_ms"] == [10.0, 10.0, 10.0] and sh["tail"] == 1.0 and len(sh["shape"]) == 25
    short = quiet.copy()
    for k in range(6):
        short[5050 + 9000 * k: 5400 + 9000 * k] = 0
    assert GS.shape_pooled([GS.spont_reading(short, 1000, True)[0]])["tail"] == 0.0
    assert GS.shape_pooled([{"climb_ms": [], "shape_n": 0, "shape_sum": None}]) == {"climb_ms": None, "tail": None, "shape": None}
    hits = {0.0025: 0, 0.005: 0, 0.01: 1, 0.02: 2, 0.04: 5, 0.08: 7}
    early = {0.0025: 1, 0.005: 1, 0.01: 1, 0.02: 1, 0.04: 2, 0.08: 2}
    well = {"part": "nmda_x4", "scale": 1.0, "spont_per_min": 2.0, "burst_ms": 50.0, "peak_share_10ms": 0.4, "scored": True,
            "random": 0.01, "by_kick": {str(f): {"hit": [hits[f], 10], "rate_sum": [0, 10 * early[f], 0, 0, 0],
                                                 "hit_rate_sum": [0, 0, 0, 0, 1.5 * hits[f]], "spikes_0_14": 100} for f in GS.KICKS},
            "climb_ms": [40.0, 50.0], "shape_n": 1, "shape_sum": [1.0] * 121}
    p = GS.pooled([well, well], GS.SLOW_GATE)
    assert p["passes"] and p["checks"]["climb"] and p["checks"]["tail"] and p["climb_ms"][1] == 45.0 and p["tail"] == 1.0
    assert not GS.pooled([well, well | {"climb_ms": [10.0, 20.0]}], GS.SLOW_GATE)["checks"]["climb"]
    assert "climb" not in GS.pooled([well, well])["checks"]
    pilot = {"control@1.0": {"spont_per_min": [0.2]}, "control@1.1": {"spont_per_min": [2.0]}, "control@1.05": {"spont_per_min": [1.0]},
             "nmda_x4@0.4": {"spont_per_min": [0.0]}}
    pk = GS.picked(pilot)
    assert pk["control"] == (1.05, 1.1) and pk["nmda_x4"] == () and set(pk) == set(GS.SLOW_PARTS)
    arms = GS.slow_arms(False, pk)
    assert [(a, s) for a, _, s in arms] == [("control", 1.05), ("control", 1.1)]
    assert GS.stem_of(("g", {}, 0, {}, False, None, None)) != GS.stem_of(("g", {}, 0, {}, False, None, arms))


def test_episode_screen_per_well_facilitation_slow_pool_and_scoring():
    import dataclasses
    import math

    import torch

    GS = load("group_screen")
    cfg = dataclasses.replace(GS.group_config(GS.base_params(), 0, 2, True), device="cpu")

    def stepped(arms, steps=300):
        c = GS.Group(cfg)
        c.set_parts(arms, [1.3, 1.3])
        spikes = torch.stack([c.substep() for _ in range(steps)])
        return c, spikes

    base, s0 = stepped([{}, {}])
    same, s1 = stepped([{"stf_ms": cfg.stf_tau_ms}, {"slow_ms": 30000.0, "slow_x": 0.0}])
    assert s0.sum() > 0 and torch.equal(s0, s1) and torch.equal(base.v, same.v) and torch.equal(base.stp_uf, same.stp_uf)
    assert base.stf_decay is None and base.slow_inc is None and same.i_slow.abs().sum() == 0
    slow, s2 = stepped([{}, {"slow_ms": 30000.0, "slow_x": 3.0}])
    n = cfg.n_neurons
    step = 3.0 * cfg.adapt_inc * cfg.tau_adapt_ms / 30000.0
    assert torch.equal(slow.slow_inc[:n], torch.zeros(n)) and math.isclose(float(slow.slow_inc[n]), step, rel_tol=1e-6)
    i = torch.zeros(2 * n)
    for s in s2:
        i = i * slow.slow_decay + slow.slow_inc * s
    assert torch.equal(i, slow.i_slow) and slow.i_slow[:n].sum() == 0 and slow.i_slow[n:].sum() > 0
    fac, _ = stepped([{"stf_ms": 5000.0}, {}])
    assert math.isclose(float(fac.stf_decay[0]), math.exp(-cfg.dt_ms / 5000.0), rel_tol=1e-6)
    assert math.isclose(float(fac.stf_decay[n]), math.exp(-cfg.dt_ms / cfg.stf_tau_ms), rel_tol=1e-6)
    x = np.zeros(30000, int)
    x[1000:1060] = 30
    x[9000:9040] = 30
    assert GS.quiet_bursts(x, 1000) == [[1000, 1060, 1800], [9000, 9040, 1200]]
    rec = GS.BRD.episode_record({"quiet_bursts": GS.quiet_bursts(x, 1000)}, 30.0)
    assert rec["st"].tolist() == [1.0, 9.0] and rec["en"].tolist() == [1.06, 9.04] and rec["size"].tolist() == [1800.0, 1200.0]
    assert GS.BRD.episode_record({"quiet_bursts": []}, 30.0)["st"].shape == (0,)
    r = np.random.default_rng(3)

    def well(starts, part):
        return {"part": part, "scale": 1.0, "quiet_bursts": [[int(t * 1000), int(t * 1000) + 300, 100] for t in starts]}

    rows = []
    for k in range(2):
        heads = np.cumsum(25.0 + r.exponential(65.0, 40))
        epi = np.concatenate([h + 5.0 * np.arange(2 + j % 2) for j, h in enumerate(heads[heads < 1180])])
        flat = np.sort(r.uniform(0, 1195, len(epi)))
        rows.append({"wells": [well(epi, "facil_5s"), well(flat[np.r_[True, np.diff(flat) > 0.5]], "control")]})
    rd = GS.episode_reading(rows, 1200.0, GS.BRD.EPISODE | {"surrogates": 60})
    ep, fl = rd["arms"]["facil_5s@1.0"], rd["arms"]["control@1.0"]
    assert ep["passes"] and rd["passing"] == ["facil_5s@1.0"] and ep["median_gap_s"] == 5.0 and 0.55 < ep["short_gaps"]["real"] < 0.65
    assert not fl["checks"]["beyond_drift"] and not fl["checks"]["early"] and not fl["passes"]
    pieces = {"st": np.array([1.0, 1.1, 5.0, 30.0]), "en": np.array([1.05, 1.2, 5.3, 30.5]), "size": np.array([1.0, 2.0, 3.0, 4.0]),
              "dur_s": 60.0}
    m = GS.BRD.merge_record(pieces, 0.5)
    assert m["st"].tolist() == [1.0, 5.0, 30.0] and m["en"].tolist() == [1.2, 5.3, 30.5] and m["size"].tolist() == [3.0, 3.0, 4.0]
    assert GS.BRD.merge_record(pieces, 0.0) is pieces
    split = [{"wells": [w | {"quiet_bursts": [q for b in w["quiet_bursts"] for q in ([b[0], b[0] + 40, 50], [b[0] + 140, b[0] + 300, 50])]}
                        for w in r["wells"]]} for r in rows]
    e60 = GS.BRD.EPISODE | {"surrogates": 60}
    raw = GS.episode_reading(split, 1200.0, e60)["arms"]["facil_5s@1.0"]
    fixed = GS.episode_reading(split, 1200.0, e60, merge_s=0.5)["arms"]["facil_5s@1.0"]
    assert raw["median_gap_s"] == 0.14 and fixed["short_gaps"] == ep["short_gaps"] and fixed["hazard"] == ep["hazard"]
    assert fixed["passes"] and fixed["burst_ms"] == [300.0, 300.0, 300.0]
    mr = GS.merged_readings(split, 1200.0, {"x": [GS.BRD.episode_record(w, 1200.0) for w in split[0]["wells"][:1]]}, (0.5,))
    assert mr["0.5"]["passing"] == ["facil_5s@1.0"] and mr["0.5"]["real"]["x"]["median_gap_s"] == 5.0
    assert GS.brief({"recordings": 0, "checks": {"bursts": False}}) == {"bursts": 0, "checks": {"bursts": False}, "passes": False}
    assert GS.episode_checks({"recordings_scored": 1}, 2) == {"bursts": False}
    hz = [{"from": a, "to": b, "ratio": q} for (a, b), q in zip(zip(GS.BRD.EPISODE["hazard_edges_s"][:-1],
                                                                 GS.BRD.EPISODE["hazard_edges_s"][1:]), [1.4, 1.0, 0.8, None, 0.5])]
    summ = {"recordings_scored": 2, "hazard": hz, "short_gaps": {"real": 0.5, "beyond_drift": True}, "median_gap_s": 8.0}
    ch = GS.episode_checks(summ, 2)
    assert ch == {"bursts": True, "beyond_drift": True, "short": True, "early": True, "late": False, "median": True}
    pk = GS.picked({"facil_5s@0.6": {"spont_per_min": [0.0]}, "facil_5s@0.7": {"spont_per_min": [1.0]},
                    "facil_5s@0.8": {"spont_per_min": [3.0]}, "facil_5s@0.9": {"spont_per_min": [5.0]},
                    "facil_5s@1.0": {"spont_per_min": [5.0]}}, GS.EPI_PICK, GS.EPI_PARTS)
    assert pk["facil_5s"] == (0.7, 0.8, 0.9) and set(pk) == set(GS.EPI_PARTS)
    sm = GS.slow_arms(True, GS.EPI_PILOT_SCALES, GS.EPI_PARTS, GS.SMOKE_EPI)
    assert [p for p, _, _ in sm] == list(GS.SMOKE_EPI) and len(GS.slow_arms(False, GS.EPI_PILOT_SCALES, GS.EPI_PARTS)) == 75


def test_burst_readiness_time_since_burst_and_observed_over_expected():
    RD = load("burst_readiness")
    pulse = np.arange(6) * 10000.0
    hit = np.array([True, False, False, True, False, False])
    since = RD.since_last(pulse, hit, np.array([-5000.0, 25000.0]))
    assert since.tolist() == [5.0, 10.0, 20.0, 5.0, 10.0, 20.0]
    assert np.isinf(RD.since_last(pulse[:1], hit[:1], np.zeros(0))[0])
    assert RD.pulses_since_hit(hit).tolist() == [10**6, 1, 2, 3, 1, 2]
    assert RD.outside_replies(np.array([-100.0, 150.0, 400.0, 10200.0]), pulse, 300.0).tolist() == [-100.0, 400.0]
    q, src = np.array([80, 80, 450, 450]), np.zeros(4, int)
    assert RD.cell(q, np.array([True, False, True, True]), src).tolist() == [0.5, 0.5, 1.0, 1.0]
    rows = [{"q": np.array([80] * 6), "hit": hit, "since_s": since}]
    r = RD.readiness(rows, RD.READY | {"min_pulses": 1})
    assert r["pulses"] == 6 and r["hits"] == 2 and r["sources"] == 1
    assert [b["pulses"] for b in r["by_time_since_burst_s"]] == [4, 2, 0, 0, 0]
    assert r["by_time_since_burst_s"][0]["obs_over_exp"] == 1.5 and r["by_time_since_burst_s"][1]["obs_over_exp"] == 0.0
    assert [b["pulses"] for b in r["by_pulses_since_hit"]] == [2, 2, 1, 1]
    assert r["near_far"]["far_pulses"] == 0 and r["near_far"]["ratio"] is None and not r["near_far"]["slow_recovery"]
    far = [{"q": np.array([80] * 4), "hit": np.array([False, True, True, True]), "since_s": np.array([5.0, 50.0, 60.0, 90.0])}]
    nf = RD.readiness(far, RD.READY | {"min_pulses": 1})["near_far"]
    assert nf["near_oe"] == 0.0 and nf["far_oe"] == round(4 / 3, 3) and nf["ratio"] == 0.0 and nf["slow_recovery"]
    i = RD.ibis([np.array([0.0, 5000.0, 30000.0]), np.array([1000.0])])
    assert i["n"] == 2 and i["share_under_10s"] == 0.5 and i["share_under_20s"] == 0.5


def test_post_burst_trace_samples_and_recovery_times():
    import dataclasses

    import torch

    GS = load("group_screen")
    cfg = dataclasses.replace(GS.group_config(GS.base_params(), 0, 2, True), device="cpu")
    c = GS.Group(cfg)
    c.set_parts([{}, {"stf_ms": 5000.0}], [1.3, 1.3])
    for _ in range(200):
        c.substep()
    n, ne = c.n_per_well, c.n_exc
    got = GS.sample(c)
    assert got.shape == (2, len(GS.TRACE_VARS))
    for w in range(2):
        e, i = slice(w * n, w * n + ne), slice(w * n + ne, (w + 1) * n)
        want = [c.i_adapt[e], c.i_adapt[i], c.stp_x[e], c.stp_x[i], c.stp_uf[e], c.stp_uf[i], c.i_exc[e], c.i_inh[e], c.i_nmda[e],
                c.v[e]]
        assert torch.allclose(got[w], torch.stack([x.mean() for x in want]))
    quiet_s = 300.0
    ce = np.zeros(int(quiet_s * 1000), int)
    pieces = [(t, t + 0.06) for t in np.arange(20.0, 300.0, 30.0)] + [(52.0, 52.06), (110.26, 110.32)]
    for a, z in pieces:
        ce[int(round(a * 1000)):int(round(z * 1000))] = 30
    ends = np.sort([z for _, z in pieces])
    ts = (np.arange(int(quiet_s * 100)) + 1) * 0.01
    last = ends[np.clip(np.searchsorted(ends, ts, side="right") - 1, 0, None)]
    since = np.where(ts >= ends[0], ts - last, 1e3)
    st = np.zeros((len(ts), len(GS.TRACE_VARS)))
    st[:, 0] = 1.0 + 2.0 * np.exp(-since / 1.0)
    st[:, 1] = 0.5
    st[:, 2] = 1.0 - 0.5 * np.exp(-since / 8.0)
    st[:, 3] = 0.8 + 0.4 * np.exp(-since / 0.1)
    r = GS.post_burst(ce, np.zeros_like(ce), st, 1000, quiet_s)
    assert r["bursts"] == 11 and r["scored"] == 10 and r["silences"] == 10 and r["silences_under_3_5_s"] == 1
    v = r["vars"]
    assert abs(v["adapt_e"]["recovery_s"] - np.log(10)) <= 0.15 and v["adapt_e"]["lowers"] and v["adapt_e"]["holder"]
    assert abs(v["adapt_e"]["rested"] - 1.0) < 1e-3
    assert v["adapt_i"]["recovery_s"] is None and not v["adapt_i"]["lowers"] and v["adapt_i"]["ruled_out"]
    assert v["store_e"]["recovery_s"] is None and v["store_e"]["lowers"] and v["store_e"]["holder"]
    assert v["store_i"]["recovery_s"] <= 0.5 and v["store_i"]["ruled_out"] and not v["store_i"]["holder"]
    assert r["holders"] == ["adapt_e", "store_e"] and r["rested_e_per_s"] == 0.0 and max(r["e_spikes_per_s"]) == 0.0
    assert GS.post_burst(np.zeros_like(ce), np.zeros_like(ce), st, 1000, quiet_s) == {
        "bursts": 0, "scored": 0, "rested_samples": 3000, "silences_under_3_5_s": 0, "silences": 0}


def test_adapt_screen_excitatory_only_adaptation_and_verdict():
    import dataclasses
    import math

    import torch

    GS = load("group_screen")
    cfg = dataclasses.replace(GS.group_config(GS.base_params(), 0, 2, True), device="cpu")

    def stepped(arms, steps=300):
        c = GS.Group(cfg)
        c.set_parts(arms, [1.3, 1.3])
        spikes = torch.stack([c.substep() for _ in range(steps)])
        return c, spikes

    base, s0 = stepped([{}, {}])
    same, s1 = stepped([{"adapt_e_ms": cfg.tau_adapt_ms}, {"adapt_e_x": 1.0}])
    assert s0.sum() > 0 and torch.equal(s0, s1) and torch.equal(base.v, same.v) and torch.equal(base.i_adapt, same.i_adapt)
    assert base.adapt_step is None
    off, _ = stepped([{"adapt_e_x": 0.0}, {"adapt_e_ms": 500.0}], 1)
    n, ne = off.n_per_well, off.n_exc
    s2 = torch.stack([off.substep(torch.full((2 * n,), 100.0)) for _ in range(20)])
    assert s2[:, :ne].sum() > 0 and s2[:, ne:n].sum() > 0 and s2[:, n:n + ne].sum() > 0
    assert off.i_adapt[:ne].abs().sum() == 0 and off.i_adapt[ne:n].sum() > 0 and off.i_adapt[n:n + ne].sum() > 0
    assert math.isclose(float(off.adapt_decay[n]), math.exp(-cfg.dt_ms / 500.0), rel_tol=1e-6)
    assert math.isclose(float(off.adapt_decay[n + ne]), math.exp(-cfg.dt_ms / cfg.tau_adapt_ms), rel_tol=1e-6)
    assert float(off.adapt_step[n]) == float(off.adapt_step[ne]) == float(torch.tensor(cfg.adapt_inc))
    assert [a[0] for a in GS.adapt_arms(True)] == list(GS.SMOKE_ADAPT) and len(GS.adapt_arms(False)) == 15
    r = np.random.default_rng(5)

    def well(part, dead):
        gaps = dead + r.exponential(8.0, 400)
        st = np.cumsum(gaps + 0.3)
        st = st[st < 1190.0]
        return {"part": part, "scale": 1.1, "quiet_bursts": [[int(t * 1000), int(t * 1000) + 300, 100] for t in st],
                "post_burst": {}}

    rows = [{"wells": [well("control", 4.0), well("adapt_e_1s", 1.5), well("adapt_e_0.5s", 0.0), well("adapt_e_off", 0.0)]}
            for _ in range(2)]
    x = GS.adapt_reading(rows, 1200.0)
    ratio = x["ratio_0.5_3.5"]
    assert x["verdict"] == "excitatory adaptation holds it", x
    assert ratio["control"] == 0.0 and ratio["adapt_e_1s"] < ratio["adapt_e_0.5s"] and min(ratio["adapt_e_0.5s"], ratio["adapt_e_off"]) >= 0.8
    assert x["arms"]["control"]["under_10_5_s"] < x["arms"]["adapt_e_off"]["under_10_5_s"] and x["arms"]["control"]["burst_ms"] == 300.0
    bare = [{"wells": [{k: v for k, v in w.items() if k != "post_burst"} for w in row["wells"]]} for row in rows]
    assert GS.arm_readings(bare, 1200.0, 0.5, (0.5, 3.5, 10.5))["control"]["window"] == x["arms"]["control"]["window"]
    arm = lambda ratio, bursts=20, sil=100: {"window": {"silences": sil, "bins": [{"ratio": ratio, "bursts": bursts}]}}  # noqa: E731
    v = GS.adapt_verdict
    assert v({"control": arm(0.3), "adapt_e_1s": arm(0.4), "adapt_e_0.5s": arm(0.5), "adapt_e_off": arm(0.6)})["verdict"] == "not excitatory adaptation"
    assert v({"control": arm(0.3), "adapt_e_1s": arm(0.4), "adapt_e_0.5s": arm(0.9), "adapt_e_off": arm(0.6)})["verdict"] == "partly"
    assert v({"control": arm(0.3), "adapt_e_1s": arm(1.0), "adapt_e_0.5s": arm(0.9), "adapt_e_off": arm(0.9)})["verdict"] == "partly"
    assert v({"control": arm(0.3), "adapt_e_1s": arm(0.5), "adapt_e_0.5s": arm(0.9, 4), "adapt_e_off": arm(0.9)})["verdict"] == "partly"
    assert v({"control": arm(0.8), "adapt_e_1s": arm(0.9), "adapt_e_0.5s": arm(1.0), "adapt_e_off": arm(1.0)})["verdict"] == "control not quiet"
    assert v({"control": arm(0.3, sil=29), "adapt_e_1s": arm(0.5), "adapt_e_0.5s": arm(0.9), "adapt_e_off": arm(0.9)})["verdict"] == "too few"


def test_combo_screen_verdict_and_kick_pooling():
    GS = load("group_screen")

    def arm(early, late, first=1.0, sil=100):
        return {"window": {"silences": sil, "bins": [{"ratio": early, "drift_band": [0.75, 1.25]},
                                                     {"ratio": late, "drift_band": [0.8, 1.2]}]},
                "bins": {"bins": [{"ratio": first, "drift_band": [0.5, 1.5]}]}}

    v = lambda *a, **k: GS.combo_arm(arm(*a, **k))["verdict"]  # noqa: E731
    assert v(0.9, 1.8) == "real-like" and GS.combo_arm(arm(0.9, 1.8))["late_band_hi"] == 1.2
    assert v(0.9, 1.3) == v(0.5, 1.8) == v(0.9, 1.8, first=1.7) == "late rise"
    assert v(0.9, 1.1) == v(0.9, None) == "no rise" and v(0.9, 1.8, sil=29) == "too few"
    kicks = {"arms": {"a@1.1": {"share": {"0.01": [3, 10, 0.3]}}, "a@1.2": {"share": {"0.01": [1, 10, 0.1]}},
                      "b@1.1": {"checks": {"spont": False}}}}
    assert GS.kick_share(kicks, "a") == [4, 20, 0.2] and GS.kick_share(kicks, "b") is None
    arms = GS.combo_arms(False)
    assert len(arms) == 15 and {a[0] for a in arms} == set(GS.COMBO_PARTS) and [a[0] for a in GS.combo_arms(True)] == list(GS.SMOKE_COMBO)
    assert all(GS.COMBO_PARTS[p]["adapt_e_ms"] == 500.0 for p in GS.COMBO_RULE["combos"])


def test_burst_silence_hazard_and_delayed_or_immediate_peak():
    RD = load("burst_readiness")
    rec = {"st": np.array([0.0, 3.0, 10.0]), "en": np.array([1.0, 4.0, 11.0]), "size": np.ones(3), "dur_s": 20.0}
    ev, risk = RD.silence_hazard([rec], (0.5, 1.0, 2.0, 3.5))
    assert ev.tolist() == [0.0, 0.0, 1.0] and risk.tolist() == [1.5, 3.0, 3.0]
    b = lambda lo, n, q: {"from": lo, "bursts": n, "ratio": q}  # noqa: E731
    assert RD.silence_verdict([b(0.5, 9, 0.5), b(1.0, 9, 1.0), b(2.0, 9, 2.0)]) == "delayed"
    assert RD.silence_verdict([b(0.5, 9, 3.0), b(1.0, 9, 1.0), b(2.0, 9, 2.0)]) == "immediate"
    assert RD.silence_verdict([b(0.5, 9, 1.8), b(1.0, 9, 1.0), b(2.0, 9, 2.0)]) == "flat"
    assert RD.silence_verdict([b(0.5, 0, 0.0), b(1.0, 2, 5.0), b(2.0, 9, 2.0)]) == "delayed"
    assert RD.silence_verdict([b(0.5, 1, None), b(1.0, 2, 1.0)]) == "too few"

    def process(seed, lo, hi):
        r = np.random.default_rng(seed)
        st, t = [], 5.0
        while t < 1790.0:
            st.append(t)
            t += 1.0 + (r.uniform(lo, hi) if r.random() < 0.6 else 10.0 + r.exponential(40.0))
        st = np.array(st)
        return {"st": st, "en": st + 1.0, "size": np.ones(len(st)), "dur_s": 1800.0}

    s = RD.SILENCE | {"surrogates": 40}
    late = RD.silence_reading([process(k, 2.0, 5.0) for k in range(4)], 0, 0.5, s["edges_s"], s)
    soon = RD.silence_reading([process(10 + k, 0.5, 1.0) for k in range(4)], 1, 0.5, s["edges_s"], s)
    assert late["verdict"] == "delayed" and soon["verdict"] == "immediate" and late["recordings"] == 4
    assert late["bins"][0]["bursts"] == late["bins"][1]["bursts"] == 0 and late["bins"][2]["ratio"] > 2.0
    assert all(len(x["drift_band"]) == 2 for x in late["bins"]) and late["bins"][2]["drift_band"][1] < late["bins"][2]["ratio"]
    m = RD.merge_record(process(0, 0.1, 0.2), 0.5)
    assert (m["st"][1:] - m["en"][:-1] >= 0.5).all()
    assert RD.silence_reading([process(0, 2.0, 5.0) | {"st": np.zeros(2), "en": np.ones(2)}], 0, 0.5, s["edges_s"], s) == {
        "recordings": 0, "verdict": "too few"}


def test_group_bursts_split_follow_ups_by_group_and_score_coverage_and_leaders():
    RD = load("burst_readiness")

    def burst(T, offs):
        return [(T + o + 5.0 * j, c) for c, o in offs.items() for j in range(6)]

    sp = sorted(burst(1000, {0: 0, 1: 10, 2: 20}) + burst(1300, {2: 0, 0: 5, 1: 9}) + burst(8000, {3: 0, 4: 5, 5: 10})
                + burst(12000, {3: 0, 0: 5, 1: 10, 2: 15}))
    t, c = np.array([x[0] for x in sp]), np.array([x[1] for x in sp])
    lab = np.array([0, 0, 0, 1, 1, 1, -1, -1])
    r = RD.group_bursts(t, c, 30.0, lab, 0.5)
    assert r["dom"].tolist() == [0, 1, 0] and np.allclose(r["st"], [1.0, 8.0, 12.0]) and r["size"].tolist() == [36.0, 18.0, 24.0]
    assert {k: round(v) for k, v in r["on"][0].items()} == {0: 1000, 1: 1010, 2: 1020} and round(r["on"][2][3]) == 12000
    assert [len(x["st"]) for x in RD.group_trains([r])] == [2, 2]
    assert RD.group_bursts(t[:0], c[:0], 30.0, lab, 0.5)["dom"].shape == (0,)

    rec = {"st": np.array([0.0, 3.0, 10.0]), "en": np.array([1.0, 4.0, 11.0]), "dom": np.array([0, 1, 1]), "dur_s": 20.0}
    ev, risk = RD.follow_hazard([rec], (0.5, 1.0, 2.0, 3.5))
    assert ev.tolist() == [[0, 0, 0], [0, 0, 1]] and risk.tolist() == [1.5, 3.0, 3.0]

    rng = np.random.default_rng(3)
    st0 = np.sort(rng.uniform(0, 500, 20))
    st0 = st0 + np.arange(20) * 3.0
    labs = np.arange(20) % 3
    a = RD.drift_surrogate(st0, st0 + labs + 1.0, 600.0, np.random.default_rng(5))
    b = RD.drift_surrogate(st0, st0 + labs + 1.0, 600.0, np.random.default_rng(5), labels=labs)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.allclose(b[1] - b[0], b[2] + 1.0)

    def pairs(seed):
        g, st, dom, t_ = np.random.default_rng(seed), [], [], 5.0
        while t_ < 1700.0:
            st += [t_, t_ + 1.0 + g.uniform(4.0, 6.0)]
            dom += [0, 1]
            t_ = st[-1] + 1.0 + 10.0 + g.exponential(40.0)
        st = np.array(st)
        return {"st": st, "en": st + 1.0, "size": np.ones(len(st)), "dur_s": 1800.0, "dom": np.array(dom),
                "lab": np.array([0, 0, 1, 1, -1, -1, -1, -1]), "on": [{0: 0.0, 1: 1.0} if d == 0 else {2: 0.0, 3: 1.0} for d in dom]}

    recs = [pairs(k) for k in range(4)]
    gz = RD.GROUPS | {"shuffles": 40}
    win = RD.follow_reading(recs, 0, 0.5, gz["window_s"], gz)
    within = RD.silence_reading(RD.group_trains(recs), 0, 0.5, gz["edges_s"], RD.SILENCE | {"surrogates": 40})
    v = RD.group_verdict(within, win, gz)
    assert win["recordings"] == 4 and win["other"][1]["ratio"] > 1.5 and win["same"][1]["bursts"] == 0 and v["verdict"] == "between"
    assert RD.follow_reading([recs[0] | {"dom": np.zeros(len(recs[0]["dom"]), int)}], 0, 0.5, gz["window_s"], gz) == {"recordings": 0}
    assert RD.group_verdict({"verdict": "delayed", "bins": [{"from": 5.0, "bursts": 9, "ratio": 2.0}]}, win, gz)["verdict"] == "both"
    assert RD.group_verdict({"verdict": "flat", "bins": []}, {"recordings": 0}, gz)["verdict"] == "neither"

    cv = RD.coverage_reading(recs, 0, gz)
    assert cv["coverage"][1] == 1.0 and cv["whole_share"] == 1.0 and cv["coverage_reading"] == "whole"
    assert cv["top_leader"][1] == 1.0 and cv["start_reading"] == "fixed" and 0.5 <= cv["top_leader_chance"][1] < 0.8
    half = [x | {"on": [{0: 1.0 * (k // 2 % 2), 1: 1.0 - k // 2 % 2} if d == 0 else {2: 0.0} for k, d in enumerate(x["dom"])]} for x in recs]
    hv = RD.coverage_reading(half, 0, gz)
    assert hv["coverage"][0] == 0.5 and hv["start_reading"] == "varied" and hv["coverage_reading"] == "partial"
    pos = np.array([[0.0, 0.0], [10.0, 0.0], [300.0, 0.0], [305.0, 0.0], [310.0, 0.0]])
    assert RD.true_labels(pos, np.array([2, 2, 1, 1, 0]), np.array([[0.0, 5.0], [306.0, 0.0], [900.0, 0.0]]), 60.0).tolist() == [2, 1, -1]


def test_twin_card_bands_scores_kept_counts_and_measures():
    TC, RD = load("twin_card"), load("burst_readiness")
    assert TC.band([1.0, None, 2.0]) is None
    b = TC.band(list(np.arange(21.0)))
    assert b == {"p5": 1.0, "median": 10.0, "p95": 19.0, "n": 21}
    sc = TC.score([{"rate_hz": 0.5}, {"rate_hz": 1.0}, {"rate_hz": 30.0}, {"rate_hz": None}], {"rate_hz": b})
    assert sc["rate_hz"] == {"value": 1.0, "n": 3, "in": True, "inside": 1} and "bursts_min" not in sc
    assert TC.differs(TC.REAL, "quiet") == [] and TC.differs(TC.SOURCE["base"], "pulse") == []
    assert [d.split(":")[0] for d in TC.differs(TC.SOURCE["stored_arms"], "quiet")] == ["dead_time"]
    assert [d.split(":")[0] for d in TC.differs(TC.SOURCE["f_ignite"], "pulse")] == ["dead_time"]
    assert [d.split(":")[0] for d in TC.differs(TC.SOURCE["screens"], "kick")] == ["pulses"]
    other = TC.score([{"rate_hz": 1.0}, {"small_all8": 0.5}], {"rate_hz": b, "small_all8": b}, TC.SOURCE["f_ignite"])
    assert "in" not in other["rate_hz"] and "in" not in other["small_all8"] and other["small_all8"]["not_comparable"]
    assert not TC.verdict(TC.score([{f: 1.0 for k in TC.MUST_KINDS for f in TC.must_rows(k)}],
                                   {f: b for k in TC.MUST_KINDS for f in TC.must_rows(k)}, TC.SOURCE["stored_arms"]))["pass"]

    def train(seed):
        g = np.random.default_rng(seed)
        st = np.cumsum(1.0 + g.exponential(6.0, 120))
        st = st[st < 1700.0]
        return {"st": st, "en": st + 0.3, "size": np.ones(len(st)), "dur_s": 1800.0, "dom": np.arange(len(st)) % 2}

    recs, kp, kf = [train(k) for k in range(6)], {}, {}
    sil = dict(RD.SILENCE, surrogates=30)
    plain = RD.silence_reading(recs, 0, 0.5, (0.5, 3.5, 10.5), sil)
    kept = RD.silence_reading(recs, 0, 0.5, (0.5, 3.5, 10.5), sil, keep=kp)
    assert kept == plain and kp["ev"].shape == (6, 2) and kp["cev"].shape == (6, 2)
    full = kp["ev"].sum(0) / kp["risk"].sum(0) / (kp["cev"].sum(0) / kp["crisk"].sum(0))
    assert np.allclose(full, [x["ratio"] for x in plain["bins"]], atol=1e-3)
    gz = RD.GROUPS | {"shuffles": 30}
    fol = RD.follow_reading(recs, 0, 0.5, (0.5, 3.5, 10.5), gz, keep=kf)
    assert fol == RD.follow_reading(recs, 0, 0.5, (0.5, 3.5, 10.5), gz) and kf["ev"].shape == (6, 2, 2)
    other = kf["ev"][:, 1].sum(0) / kf["risk"].sum(0) / (kf["cev"][:, 1].sum(0) / kf["crisk"].sum(0))
    assert np.allclose(other, [x["ratio"] for x in fol["other"]], atol=1e-3)
    for k, j, oth in ((kp, 1, False), (kf, 0, True)):
        bb = TC.boot_band(k, np.random.default_rng(1), j, oth)
        ref = other[0] if oth else full[1]
        assert bb["n"] == 6 and bb["p5"] <= ref <= bb["p95"]

    kicks = {"arms": {"a@1": {"share": {"0.01": [1, 10, 0.1], "0.04": [4, 10, 0.4], "0.08": [6, 10, 0.6]}},
                      "a@2": {"share": {"0.01": [9, 10, 0.9], "0.04": [9, 10, 0.9], "0.08": [9, 10, 0.9]}},
                      "b@1": {"spont_per_min": [2.0]}}}
    one, both = TC.kick_cells(kicks, "a", "a@1"), TC.kick_cells(kicks, "a")
    assert np.isclose(one["g_small"], 0.1) and np.isclose(one["g_trend"], 0.4)
    assert np.isclose(both["g_small"], 0.5) and np.isclose(both["g_trend"], 0.2) and TC.kick_cells(kicks, "b") == {}

    w8 = {"by_charge": {q: {"rested": [h, 20]} for q, h in (("80", 2), ("160", 4), ("200", 9), ("300", 8), ("450", 12))}}
    w1 = {"by_charge": {"400": {"rested": [1, 10]}}}
    wp = TC.well_pulses(w8, w1)
    assert np.isclose(wp["small_all8"], 0.15) and np.isclose(wp["large_all8"], 0.5) and np.isclose(wp["trend"], 0.35) and wp["single"] == 0.1
    assert TC.well_pulses(None, None) == {} and set(TC.well_pulses(None, w1)) == {"single"}

    must = {f: {"in": True} for k in TC.MUST_KINDS for f in TC.must_rows(k)}
    one, pulse = must | {"join_ms": {"in": False}}, must | {"trend": {"in": False}}
    gone = {f: v for f, v in must.items() if f != "single"}
    assert TC.verdict(must)["pass"] and TC.verdict(must)["inside"] == TC.verdict(must)["of"] == 19 and TC.verdict(one)["pass"]
    assert TC.verdict(must | {"rest_ratio": {"in": False}})["missed"]["reply"] == ["rest_ratio"]
    assert not TC.verdict(must | {"rest_ratio": {"in": False}})["pass"]
    assert not TC.verdict(one | {"burst_hz": {"in": False}})["pass"] and TC.verdict(pulse)["missed"]["pulse"] == ["trend"]
    assert not TC.verdict(pulse)["pass"] and not TC.verdict(gone)["pass"] and TC.verdict(gone)["passes_read_rows"]
    assert TC.verdict(gone)["unread"] == ["single"]
    lim = {f: {"p5": 0.0, "p95": 1.0} for k in ("quiet", "pulse") for f in TC.must_rows(k)}
    q = {f: 0.5 for f in TC.must_rows("quiet")}
    days = [{"small_all8": 0.5, "large_all8": 0.5, "trend": 0.0}, {"small_all8": 0.5, "large_all8": 2.0, "trend": 1.5}]
    rc = TC.real_check({"quiet": [q, q | {"rate_hz": 2.0}, q | {"rate_hz": 2.0, "within": 2.0}, q | {"rise_ms": None}],
                        "pulse_all8": days, "pulse_single": [{"single": 0.0}]}, lim)
    assert rc == {"quiet": [2, 3], "pulse_all8": [1, 2], "pulse_single": [1, 1]}

    sp = []
    for k, T in enumerate(np.arange(2.0, 598.0, 8.0)):
        sp += [(T * 1000.0 + c % 4 * 20.0 + 5.0 * j, c) for c in (range(4) if k % 2 == 0 else range(4, 8)) for j in range(15)]
    g = np.random.default_rng(0)
    sp = sorted(sp + [(x, c) for c in range(8) for x in g.uniform(0, 600000.0, 60)])
    t, c = np.array([x[0] for x in sp]), np.array([x[1] for x in sp])
    xy = np.arange(8)[:, None] * np.array([200.0, 0.0])
    m = TC.measures(t, c, 600.0, np.hypot(*(xy[:, None] - xy[None]).transpose(2, 0, 1)))
    assert m["bursts_min"] == 7.5 and m["burst_ms"] == 130.0 and m["join_ms"] == 60.0 and m["short_gaps"] == 1.0
    assert m["within"] > 0.8 and abs(m["between"]) < 0.05 and m["ibi_cv"] < 0.01


def test_card_counts_local_events_and_reads_replies_as_the_real_session_does():
    import pytest

    TC = load("twin_card")
    sp = [(20000.0 * k + 1000.0 + 10.0 * j, 5) for k in range(30) for j in range(5)]
    sp += [(30000.0 * k + 7000.0 + 10.0 * j, c) for k in range(20) for j in range(5) for c in (1, 2)]
    sp += [(60000.0 * k + 13000.0 + 10.0 * j, c) for k in range(10) for j in range(7) for c in (3, 4, 6)]
    a = np.array(sorted(sp))
    got_le = TC.local_events(a[:, 0], a[:, 1].astype(int), 600.0)
    assert got_le["local1_min"] == 3.0 and got_le["local2_min"] == 2.0 and np.isclose(got_le["local_share"], 5 / 6)

    g = np.random.default_rng(0)
    quiet = [(T + 5.0 * j, c) for T in np.arange(1000.0, 599000.0, 7000.0) for c in range(4) for j in range(10)]
    quiet += [(T + 5.0 * j, c) for T in np.arange(4500.0, 599000.0, 11000.0) for c in range(4, 8) for j in range(10)]
    quiet += [(x, c) for c in range(8) for x in g.uniform(0, 600000.0, 60)]
    q = np.array(sorted(quiet))
    stims, sp, last = [(699600.0, 0, 200.0), (699800.0, 4, 200.0)], [], {0: 699600.0, 1: 699800.0}
    start = 700000.0
    for gap, lead in ((200.0, 0.0), (900.0, 500.0), (6000.0, 6000.0)):
        start += lead
        for k in range(96):
            T, e = start + gap * k, k % 8
            n = 4 if T - last[e // 4] >= 5000.0 else 2
            last[e // 4] = T
            stims.append((T, e, 400.0))
            sp += [(T + 20.0 + 10.0 * j, r) for r in range(8) if r != e and r // 4 == e // 4 for j in range(n)]
        start = T
    st, r = np.array(stims), np.array(sorted(sp))
    got = TC.model_replies([(r[:, 0], r[:, 1], st[:, 0], st[:, 1], st[:, 2])], (q[:, 0], q[:, 1].astype(int), 600.0))
    assert got["same_fast"] == got["same_slow"] == 2.0 and got["other_fast"] == got["other_slow"] == 0.0
    assert got["rest_ratio"] == 2.0 and got["wires"] == 1.0
    off = TC.model_replies([(r[:, 0], r[:, 1], st[:, 0], st[:, 1], np.full(len(st), 200.0))], (q[:, 0], q[:, 1].astype(int), 600.0))
    assert off["same_fast"] is None and off["rest_ratio"] is None
    assert TC.reply_band([1.0, None, 2.0]) == {"p5": 0.667, "median": 1.5, "p95": 3.0, "n": 2, "organoid_range_widened": [2 / 3, 1.5]}
    up = TC.reply_band([0.04, 0.1], upper_only=True)
    assert up["p5"] is None and up["p95"] == 0.15 and up["upper_only"]
    sc = TC.score([{"other_fast": 0.0, "wires": 1.0}] * 3 + [{"other_fast": -0.02, "wires": 0.0}] * 5,
                  {"other_fast": up, "wires": {"p5": 0.5, "p95": 1.0}})
    assert sc["other_fast"]["in"] and sc["wires"]["value"] == 0.375 and not sc["wires"]["in"] and sc["wires"]["inside"] == 3
    with pytest.raises(ValueError):
        TC.model_replies([(r[:, 0], r[:, 1], st[:, 0], st[:, 1], st[:, 2]), (r[:, 0], r[:, 1], st[:, 0], st[:, 1], st[:, 2])],
                         (q[:, 0], q[:, 1].astype(int), 600.0))
    assert TC.differs(TC.REAL, "reply") == [] and TC.differs(TC.SOURCE["stored_arms"], "reply")


def test_stage1_v2_space_invariants_ranking_and_plasticity_reading():
    S1 = load("stage1_v2")
    arms = S1.sobol_arms(4)
    assert len(arms) == 8
    assert sum(a["params"]["clusters"] == 0 and a["params"]["bridge"] == 1.0 for a in arms) == 4
    assert sum(a["params"]["clusters"] == 3 and 0.002 <= a["params"]["bridge"] <= 0.25 for a in arms) == 4
    for a in arms:
        u = S1.unit_of(a["params"])
        assert np.all((u >= 0.0) & (u <= 1.0))
        ccfg, mcfg = S1.configs_of(a["params"], wells=1, seed=0)
        assert ccfg.stp_ee == (a["params"]["stp_ee_u"], a["params"]["stp_ee_rec_ms"], 0.0)
        assert mcfg.amp_uv == a["params"]["amp_uv"] and mcfg.axon_reach_um == a["params"]["axon_reach_um"]

    good = {"name": "g", "params": arms[0]["params"], "rejected": None,
            "quantiles": {"exc": {"median": 0.4, "silent": 0.1}},
            "quiet": {"rate_hz": 1.5, "bursts_min": 1.0, "local_share": 0.85, "burst_ms": 500.0, "burst_hz": 60.0,
                      "within": 0.65, "between": 0.05},
            "pulses": {"small_all8": 0.15, "trend": 0.2, "single": 0.05},
            "neuron_reply": {"all8": {"large": {"e_frac_0_14": 0.12}}}}
    bad = good | {"name": "b", "params": arms[1]["params"], "quiet": good["quiet"] | {"within": 0.1}}
    good["invariants"], bad["invariants"] = S1.invariants_of(good), S1.invariants_of(bad)
    assert good["invariants"]["passed"] == 6 and good["invariants"]["penalty"] == 0.0
    assert bad["invariants"]["passed"] == 5 and not bad["invariants"]["checks"]["groups"]
    assert S1.rank_rows([bad, good])[0]["name"] == "g"
    refs = S1.refine_arms([bad], n_top=1, per_parent=3)
    assert len(refs) == 3 and refs[-1]["params"]["family"] != bad["params"]["family"]
    srefs = S1.refine_arms([bad], n_top=1, per_parent=2, n_slow=4)
    assert len(srefs) == 6 and srefs[2]["name"] == "slow_0" and all(r["params"]["family"] == "rosette" for r in srefs[2:])
    ci = S1.card_invariants({"score": {k: {"value": v} for k, v in (good["quiet"] | good["pulses"]).items()},
                             "quantiles": good["quantiles"], "neuron_reply": good["neuron_reply"]})
    assert ci["passed"] == 6 and ci["core_ok"]


def test_stage15_v2_space_anchors_invariants_and_reply_check():
    S15 = load("stage15_v2")
    arms = S15.arms_15a(n_sobol=4, n_anchors=4)
    assert len(arms) == 8 and [a["name"] for a in arms[:4]] == [n for n, _ in S15.ANCHORS]
    for a in arms:
        u = S15.unit_of(a["params"])
        assert np.all((u >= 0.0) & (u <= 1.0))
        ccfg, mcfg = S15.configs_of(a["params"], wells=1, seed=0)
        assert ccfg.clusters == 3 and ccfg.refractory_exc_ms < 10.0 and mcfg.amp_min_uv == 10.0
    row = {"name": "ok", "params": arms[0]["params"], "rejected": None,
           "quantiles": {"exc": {"median": 0.5, "silent": 0.0}},
           "quiet": {"rate_hz": 1.8, "bursts_min": 1.2, "local_share": 0.82, "burst_ms": 450.0, "burst_hz": 85.0,
                     "within": 0.78, "between": 0.04},
           "map": {"same": 1.1, "other": 0.04, "max_g": 3.0, "quad": True},
           "pulses": {"small_all8": 0.1, "trend": 0.25, "single": 0.0},
           "neuron_reply": {"all8": {"large": {"e_frac_0_14": 0.05}}}}
    iv = S15.invariants_15(row)
    assert iv["passed"] == 7 and iv["of"] == 7 and iv["penalty"] == 0.0
    assert S15.reply_ok_card({"score": {"same_fast": {"value": 1.2}, "other_fast": {"value": 0.05}}})
    assert not S15.reply_ok_card({"score": {"same_fast": {"value": None}, "same_slow": {"value": None}}})

    off = {"runaway": False, "wells": [
        {"well": 0, "quad": {"enc": [0, 1], "dec": [2, 3]}, "rate_ratio": 1.0, "own": [2.0, 2.0], "cross": [0.1, 0.1]},
        {"well": 1, "quad": {"enc": [0, 1], "dec": [2, 3]}, "rate_ratio": 1.0, "own": [2.0, 2.0], "cross": [0.1, 0.1]},
        {"well": 2, "quad": None, "rate_ratio": 1.0}]}
    ok_arm = {"runaway": False, "wells": [
        {"well": 0, "quad": {"enc": [0, 1], "dec": [2, 3]}, "rate_ratio": 1.1, "own": [1.5, 1.4], "cross": [0.2, 0.2]},
        {"well": 1, "quad": {"enc": [0, 1], "dec": [2, 3]}, "rate_ratio": 1.2, "own": [1.8, 1.5], "cross": [0.3, 0.2]},
        {"well": 2, "quad": None, "rate_ratio": 1.0}]}
    collapsed = ok_arm | {"wells": [ok_arm["wells"][0] | {"own": [0.05, 0.05]}, ok_arm["wells"][1], ok_arm["wells"][2]]}
    assert S15.S1.score_plast(off, ok_arm)["ok"] and S15.S1.score_plast(off, ok_arm)["passed"] == 2
    assert not S15.S1.score_plast(off, collapsed)["ok"] and S15.S1.score_plast(off, collapsed)["passed"] == 1
    picked = S15.pick_top_15([row | {"invariants": iv}, row | {"name": "zdup", "invariants": iv},
                              row | {"name": "far", "params": arms[-1]["params"], "invariants": iv | {"penalty": 0.1}}], k=2, min_dist=0.15)
    assert [p["name"] for p in picked] == ["ok", "far"]


def test_stage16_v2_space_anchors_and_invariants():
    S16 = load("stage16_v2")
    arms = S16.arms_16a(n_sobol=4, n_anchors=4)
    assert len(arms) == 8 and [a["name"] for a in arms[:4]] == [n for n, _ in S16.ANCHORS]
    for a in arms:
        u = S16.unit_of(a["params"])
        assert np.all((u >= 0.0) & (u <= 1.0))
        ccfg, mcfg = S16.configs_of(a["params"], wells=1, seed=0)
        assert 3 <= ccfg.clusters <= 5 and ccfg.length_um < ccfg.length_inh_um
        assert ccfg.refractory_exc_ms < 10.0 and ccfg.tau_adapt_ms >= 850.0 and ccfg.w_spread >= 0.60 and mcfg.amp_min_uv == 10.0
    row = {"name": "ok", "params": arms[0]["params"], "rejected": None,
           "quantiles": {"exc": {"median": 0.6, "silent": 0.0}},
           "quiet": {"rate_hz": 2.4, "bursts_min": 2.0, "local_share": 0.90, "burst_ms": 380.0, "burst_hz": 90.0,
                     "within": 0.78, "between": 0.02},
           "map": {"same": 1.2, "other": 0.04, "max_g": 2.5, "quad": True, "responding": 0.12},
           "pulses": {"small_all8": 0.08, "trend": 0.35, "single": 0.06},
           "neuron_reply": {"all8": {"large": {"e_frac_0_14": 0.15}}}}
    iv = S16.invariants_16(row)
    assert iv["passed"] == 7 and iv["of"] == 7 and iv["penalty"] == 0.0
    iv_low_r = S16.invariants_16(row | {"map": row["map"] | {"responding": 0.04}})
    assert iv_low_r["penalty"] > iv["penalty"]
    picked = S16.pick_top_16([row | {"invariants": iv}, row | {"name": "zdup", "invariants": iv},
                              row | {"name": "far", "params": arms[-1]["params"], "invariants": iv | {"penalty": 0.1}}], k=2, min_dist=0.15)
    assert [p["name"] for p in picked] == ["ok", "far"]


def test_stage17_v2_space_anchors_and_configs():
    S17 = load("stage17_v2")
    arms = S17.arms_17a(n_sobol=4, n_anchors=4)
    assert len(arms) == 8 and [a["name"] for a in arms[:4]] == [n for n, _ in S17.ANCHORS]
    for a in arms:
        u = S17.unit_of(a["params"])
        assert np.all((u >= 0.0) & (u <= 1.0))
        ccfg, mcfg = S17.configs_of(a["params"], wells=1, seed=0)
        assert ccfg.clusters == 3 and ccfg.long_exc_frac >= 0.22 and ccfg.long_exc_um >= 220.0
        assert ccfg.length_inh_um <= 125.0 and ccfg.stp_ee[1] <= 360.0 and ccfg.stp_ei[2] <= 140.0
        assert ccfg.refractory_exc_ms < 10.0 and mcfg.amp_min_uv == 10.0
    row = {"name": "ok", "params": arms[0]["params"], "rejected": None,
           "invariants": {"passed": 7, "of": 7, "penalty": 0.0}}
    picked = S17.pick_top_17([row, row | {"name": "zdup"},
                              row | {"name": "far", "params": arms[-1]["params"], "invariants": {"passed": 7, "of": 7, "penalty": 0.1}}],
                             k=2, min_dist=0.15)
    assert [p["name"] for p in picked] == ["ok", "far"]
    assert set(S17.NUDGE_INIT) == {"s07", "s00", "s03"} and all(lo < w0 < hi for lo, hi, w0 in S17.NUDGE_INIT.values())


def test_stage18_v2_space_anchors_configs_and_ib_calibration():
    S18 = load("stage18_v2")
    arms = S18.arms_18a(n_sobol=4, n_anchors=4)
    assert len(arms) == 8 and [a["name"] for a in arms[:4]] == [n for n, _ in S18.ANCHORS]
    for a in arms:
        u = S18.unit_of(a["params"])
        assert np.all((u >= 0.0) & (u <= 1.0))
        ccfg, mcfg = S18.configs_of(a["params"], wells=1, seed=0)
        assert ccfg.clusters == 3 and ccfg.bridge == 0.004 and ccfg.delay_buckets == 16 and ccfg.conduction_um_per_ms == 120.0
        assert 0.13 <= ccfg.ib_frac <= 0.20 and 220.0 <= ccfg.ib_plat_pa <= 310.0 and 550.0 <= ccfg.ib_tau_dur_ms <= 950.0
        assert ccfg.refractory_exc_ms < 10.0 and 32.0 <= mcfg.amp_d0_um <= 38.0 and mcfg.amp_min_uv == 10.0
    nxt_dn, lo, hi = S18.next_ib_thr(2.0, None, None, too_few=True)
    assert nxt_dn < 2.0 and lo is None and hi == 2.0
    nxt_up, lo2, hi2 = S18.next_ib_thr(nxt_dn, lo, hi, too_few=False)
    assert nxt_dn < nxt_up < 2.0 and lo2 == nxt_dn and hi2 == 2.0
    row = {"name": "ok", "params": arms[0]["params"], "rejected": None,
           "invariants": {"passed": 7, "of": 7, "penalty": 0.0}}
    picked = S18.pick_top_18([row, row | {"name": "zdup"},
                              row | {"name": "far", "params": arms[-1]["params"], "invariants": {"passed": 7, "of": 7, "penalty": 0.1}}],
                             k=2, min_dist=0.15)
    assert [p["name"] for p in picked] == ["ok", "far"]
    narms = S18.nudge_arms()
    assert [a["name"] for a in narms] == ["n0_s3_ib220", "n1_a0_ib230", "n2_s03_ib235"]
    for a in narms:
        ccfg, mcfg = S18.configs_of(a["params"], wells=4, seed=0)
        assert 220.0 <= ccfg.ib_plat_pa <= 235.0 and 580.0 <= ccfg.ib_tau_dur_ms <= 640.0
        assert 16.5 <= mcfg.axon_reach_um <= 16.8 and mcfg.amp_min_uv == 10.0


def test_stage19_v2_arms_configs_and_unlock_gate():
    S19 = load("stage19_v2")
    arms = S19.arms_19()
    assert [a["name"] for a in arms] == ["m2_r152", "m1_r155"]
    for a in arms:
        ccfg, mcfg = S19.configs_of(a["params"], wells=4, seed=1)
        assert ccfg.clusters == 3 and ccfg.bridge == 0.004 and ccfg.ib_mg_gate is True and ccfg.ib_gb_shunt >= 38.0
        assert ccfg.ib_self_kick == 0.0 and ccfg.ib_tau_d_ms == 500.0 and ccfg.ib_tau_s_ms == 16000.0
        assert ccfg.w_ei_ns == 3.9 and ccfg.w_ie_ns == 7.0 and ccfg.gaba_b_ratio == 0.006
        assert mcfg.axon_term_um == 40.0 and mcfg.inh_reach_scale == 1.0 and mcfg.amp_min_uv == 10.0
    assert S19.plast_unlock_ok({"ok": True, "weights": {"ee_gt10": 0.12, "ie_ratio": 1.15}}, {"ok": True})
    assert not S19.plast_unlock_ok({"ok": True, "weights": {"ee_gt10": 0.01, "ie_ratio": 1.15}}, {"ok": True})
    assert not S19.plast_unlock_ok({"ok": True, "weights": {"ee_gt10": 0.12, "ie_ratio": 2.5}}, {"ok": True})
    assert not S19.plast_unlock_ok({"ok": True, "weights": {"ee_gt10": 0.12, "ie_ratio": 1.15}}, {"ok": False})


def test_burst_starts_tell_a_local_start_from_one_everywhere():
    BS = load("burst_starts")
    g = np.random.default_rng(0)

    def rec(pre_on, small_ch):
        sp = [(x, c) for c in range(8) for x in g.uniform(0, 600000.0, 300)]
        for T in np.arange(10000.0, 590000.0, 10000.0):
            sp += [(T + 10.0 * k, 0) for k in range(10)]
            sp += [(T + 50.0 + 20.0 * c + 10.0 * k, c) for c in range(1, 8) for k in range(10)]
            sp += [(T + d, c) for c in pre_on for d in (-380.0, -240.0, -110.0)]
            sp += [(T + 5000.0 + 20.0 * k, small_ch) for k in range(4)]
        a = np.array(sorted(sp))
        return a[:, 0], a[:, 1].astype(int)

    site = BS.starts(*rec([0], 0), 600.0)
    every = BS.starts(*rec(range(8), 3), 600.0)
    assert site["bursts"] == every["bursts"] == site["clean"] == 58 and site["small"] >= 50
    s, e = BS.summary([site]), BS.summary([every])
    assert s["locality"] > 5.0 and 0.7 < e["locality"] < 1.4 and s["top_leads"] > 0.9
    assert site["gather"] > 3.0 and every["gather"] < 0.5
    r = BS.reading({"fs369": s, "tum": s, "model": e})
    assert r["answer"] == "starts at a site" and r["small_events_gather_at_the_leader"]
    assert BS.reading({"fs369": e, "tum": s, "model": e})["answer"] == "mixed"
    assert BS.reading({"fs369": e, "tum": e, "model": e})["answer"] == "starts everywhere"


def test_card_scores_a_kept_run_and_the_locality_screen_reads_it(tmp_path):
    TC, LS = load("twin_card"), load("locality_screen")

    def burst(t0, w, n=10):
        return [(t0 + 10.0 * k, 8 * w + c) for c in range(4) for k in range(n)]

    def arrays(spikes):
        a = np.array(sorted(spikes))
        return a[:, 0], a[:, 1].astype(int)

    wells = range(3)
    qt, qc = arrays([s for w in wells for b in range(6) for s in burst(5000.0 + 10000.0 * b, w)] + [(30000.0, 24)])
    st = np.array([100000.0, 110000.0, 120000.0, 130000.0])
    sw_t, sw_c = arrays([s for w in wells for t0 in st[2:] for s in burst(t0 + 60.0, w)] + [(t0 + 20.0, 8 * w) for w in wells for t0 in st])
    s1 = np.array([200000.0, 210000.0, 220000.0, 230000.0])
    si_t, si_c = arrays([s for w in wells for s in burst(s1[0] + 60.0, w)] + [(t0 + 5.0, 8 * w) for w in wells for t0 in s1])
    z = {"quiet_t_ms": qt, "quiet_ch": qc, "sweep_t_ms": sw_t, "sweep_ch": sw_c, "stim_ms": st, "charges": np.array([80, 80, 450, 450])}
    zs = {"single_t_ms": si_t, "single_ch": si_c, "single_stim_ms": s1, "single_charges": np.full(4, 400)}
    for rule in (False, True):
        got = TC.run_pulses(z, zs, 60.0, (10000.0, 10000.0), rule)
        assert got[:3] == [{"small_all8": 0.0, "large_all8": 1.0, "trend": 1.0, "single": 0.25}] * 3 and got[3] == {}
    np.savez(tmp_path / "a.npz", **z)
    np.savez(tmp_path / "a.single.npz", **zs)
    lim = {f: {"p5": 0.0, "p95": 1.0} for f in TC.must_rows("pulse")}
    card = TC.model_card([tmp_path / "a.npz"], [tmp_path / "a.single.npz"], 60.0, (10000.0, 10000.0), lim)
    assert card["score"]["small_all8"] == {"value": 0.0, "n": 3, "in": True, "inside": 3} and card["score"]["trend"]["in"]
    assert card["raw_and_rule"]["single"] == [0.25, 0.25] and set(card["pooled_events"]) == {"dip", "return", "handoff"}
    assert card["verdict"]["missed"]["pulse"] == [] and not card["verdict"]["pass"]

    base = {"length_um": 254.96, "w_exc": 2.21}
    assert LS.arm_params("reach60", base)["length_um"] == 60.0 and "length_inh_um" not in LS.arm_params("reach60", base)
    assert LS.arm_params("reach100_inh_base", base)["length_inh_um"] == 254.96 == LS.arm_params("control", base)["length_um"]
    band = {"p5": 100.0, "p95": 300.0}
    assert LS.distance(50.0, band) == 0.25 and LS.distance(200.0, band) == 0.0 and LS.distance(None, band) is None
    bands = {f: band for f in LS.SHAPE + LS.HOLD}

    def arm(vals, ok=False):
        sc = {f: {"value": v, "in": bool(100.0 <= v <= 300.0)} for f, v in vals.items()}
        return {"score": sc, "verdict": {"pass": ok}}

    hold = {f: 200.0 for f in LS.HOLD}
    ctl = hold | {"burst_ms": 50.0, "rise_ms": 200.0, "join_ms": 20.0, "burst_hz": 400.0}
    arms = {"control": arm(ctl), "reach100": arm(ctl | {"join_ms": 70.0, "rate_hz": 350.0}),
            "reach60": arm(ctl | {"join_ms": 45.0}), "reach100_inh_base": arm(ctl)}
    r = LS.answer(arms, bands)
    assert r["answer"] == "moves" and r["arm"] == "reach100" and r["moves"]["reach100"] == ["join_ms"]
    assert r["moves"]["reach60"] == [] and r["flags"]["reach100"] == ["rate_hz"] and r["flags"]["reach60"] == []
    arms["reach60"] = arm(ctl | {"join_ms": 150.0, "burst_ms": 150.0})
    assert LS.answer(arms, bands)["answer"] == "shape" and LS.answer(arms, bands)["arm"] == "reach60"
    arms["reach100_inh_base"]["verdict"]["pass"] = True
    assert LS.answer(arms, bands)["answer"] == "passes" and LS.answer(arms, bands)["arm"] == "reach100_inh_base"


def test_cluster_screen_picks_the_strongest_setting_that_holds_and_reads_partial_events():
    CS, LS = load("cluster_screen"), load("locality_screen")
    assert CS.params_of({"modules": 2, "module_link": 0.003}, {"length_um": 254.96, "w_exc": 2.21})["module_link"] == 0.003

    def read(ok=True, shape=3):
        return {"score": {f: {"value": 1.0, "in": ok} for f in LS.HOLD} | {f: None for f in LS.SHAPE}, "shape_read": shape}

    assert CS.holds(read()) and not CS.holds(read(shape=2)) and not CS.holds(read(ok=False))
    reads = {f"{fam}_{i}": read() for fam, cs in CS.FAMILIES.items() for i in range(len(cs))}
    reads["clump50_0"], reads["clump80_0"], reads["clump80_1"] = read(ok=False), read(shape=1), read(shape=0)
    reads.update({f"modules_{i}": read(ok=False) for i in range(3)})
    assert CS.pick(reads) == {"clump50": 1, "clump80": 2, "modules": None}

    def arm(by_el, hold=True, ok=False):
        sc = {f: {"value": 200.0, "in": hold} for f in LS.HOLD} | {f: {"value": 50.0, "in": False} for f in LS.SHAPE}
        return {"score": sc, "verdict": {"pass": ok}, "events": {"per_min_by_electrodes": by_el + [0.0] * 4}}

    bands = {f: {"p5": 100.0, "p95": 300.0} for f in LS.SHAPE + LS.HOLD}
    arms = {"control": arm([0.85, 0.06, 0.5, 0.13]), "clump50": arm([6.0, 0.9, 0.5, 0.1]), "clump80": arm([5.0, 1.0, 0.4, 0.1]),
            "modules": arm([16.0, 2.5, 0.8, 0.4], hold=False)}
    r = CS.answer(arms, bands, ["clump50", "clump80", "modules"])
    assert r["answer"] == "partial" and r["arm"] == "clump80" and r["partial"] == ["clump80"]
    assert r["flags"]["modules"] == list(LS.HOLD) and r["flags"]["clump80"] == []
    arms["clump80"] = arm([4.9, 3.0, 0.4, 0.1])
    assert CS.answer(arms, bands, ["clump50", "clump80", "modules"])["answer"] == "no"
    arms["modules"]["verdict"]["pass"] = True
    assert CS.answer(arms, bands, ["clump50", "clump80", "modules"])["answer"] == "passes"


def test_structure_screen_builds_the_core_from_table6_and_reads_passes_moves_or_no():
    SS, LS, TC_ = load("structure_screen"), load("locality_screen"), load("twin_card")
    assert len(SS.CORE) == 8 and SS.CORE[0] == 1.0 and SS.CORE[1] == 0.6926 and SS.CORE[-1] == 0.1072
    assert all(abs(h * h - c) < 1e-3 for h, c in zip(SS.HALF, SS.CORE))
    assert sum(SS.TABLE6["nuclei"]) == 5329 and SS.ARMS["real"]["n_neurons"] == 5300
    p = SS.params_of(SS.ARMS["real"], {"length_um": 254.96, "w_exc": 2.21})
    assert p["density_shells"] == list(SS.CORE) and p["dome_um"] == 250.0 and p["length_um"] == 254.96

    def read(ok=True, end=0.4):
        return {"score": {f: {"value": 1.0, "in": ok} for f in LS.HOLD} | {f: None for f in LS.SHAPE}, "shape_read": 4,
                "footprint": {"end_pct": end}}

    reads = {a: read() for a in list(SS.ARMS) + list(SS.EXTRA)}
    assert SS.pick(reads) == ["real", "fewer", "dome", "dome_core"]
    reads["real"], reads["dome"] = read(end=0.3), read(ok=False)
    assert SS.pick(reads) == ["real_half", "fewer", "dome_core"]
    reads["real_half"] = read(end=0.2)
    assert SS.pick(reads) == ["fewer", "dome_core"]

    quiet, pulse = TC_.must_rows("quiet"), TC_.must_rows("pulse")
    bands = {f: {"p5": 100.0, "p95": 300.0} for f in quiet + pulse}

    def arm(pulse_v=50.0, quiet_v=200.0, ok=False, end=0.4):
        sc = {f: {"value": quiet_v, "in": 100.0 <= quiet_v <= 300.0} for f in quiet}
        sc |= {f: {"value": pulse_v, "in": 100.0 <= pulse_v <= 300.0} for f in pulse}
        return {"score": sc, "verdict": {"pass": ok}, "footprint": {"end_pct": end}}

    arms = {"control": arm(), "real": arm(pulse_v=90.0, quiet_v=50.0), "fewer": arm(pulse_v=95.0), "dome": arm(ok=True, end=0.25)}
    r = SS.answer(arms, bands, ["real", "fewer", "dome"])
    assert r["answer"] == "moves" and r["arm"] == "fewer" and r["moved"] == ["fewer"] and r["edge_like"] == ["dome"]
    assert r["card_passes"] == ["dome"] and r["passes"] == []
    arms["dome"]["footprint"]["end_pct"] = 0.31
    assert SS.answer(arms, bands, ["real", "fewer", "dome"])["answer"] == "passes"
    arms["dome"]["verdict"]["pass"], arms["fewer"] = False, arm(pulse_v=70.0)
    assert SS.answer(arms, bands, ["real", "fewer", "dome"])["answer"] == "no"


def test_combo_screen_joins_the_pieces_and_reads_passes_adds_or_no():
    CS, SS, TC_ = load("combo_screen"), load("structure_screen"), load("twin_card")
    assert CS.ARMS["dome_sub"] == {"dome_um": 250.0, "modules": 2, "module_link": 0.01}
    assert CS.ARMS["dome_sub_clumps80"] == CS.ARMS["dome_sub"] | {"clump_share": 0.8, "clumps": 8, "clump_um": 25.0}
    assert "real_half" not in CS.RULE["pilot"] and CS.RULE["pilot"] != SS.RULE["pilot"] and "edge-like" in CS.RULE["pilot"]
    jobs = SS.pilot_jobs(True, Path("/tmp/none"), CS.ARMS)
    assert [j[0][0] for j in jobs] == ["pilot_control"] + [f"pilot_{a}" for a in CS.ARMS]
    assert [j[0][0] for j in SS.pilot_jobs(True, Path("/tmp/none"))] == ["pilot_control"] + [f"pilot_{a}" for a in SS.all_arms()]
    assert jobs[2][0][1]["clump_share"] == 0.5 and jobs[2][0][1]["dome_um"] == 250.0

    quiet, pulse = TC_.must_rows("quiet"), TC_.must_rows("pulse")
    bands = {f: {"p5": 100.0, "p95": 300.0} for f in quiet + pulse}

    def arm(pulse_v=50.0, quiet_v=200.0, ok=False, end=0.4, missed=(), unread=()):
        sc = {f: {"value": quiet_v, "in": 100.0 <= quiet_v <= 300.0} for f in quiet}
        sc |= {f: {"value": pulse_v, "in": 100.0 <= pulse_v <= 300.0} for f in pulse}
        v = {"pass": ok, "missed": {"quiet": list(missed), "pulse": []}, "unread": list(unread)}
        return {"score": sc, "verdict": v, "footprint": {"end_pct": end}}

    order = list(CS.ARMS)
    arms = {"control": arm(), "dome_sub": arm(pulse_v=60.0), "dome_sub_clumps50": arm(pulse_v=90.0, missed=quiet[:2]),
            "dome_sub_clumps80": arm(pulse_v=90.0, missed=quiet[:1])}
    r = CS.answer(arms, bands, order)
    assert r["answer"] == "adds" and r["arm"] == "dome_sub_clumps80" and r["quiet_pass"] == ["dome_sub", "dome_sub_clumps80"]
    arms["dome_sub_clumps80"]["verdict"]["unread"] = quiet[1:2]
    assert CS.answer(arms, bands, order)["answer"] == "no"
    arms["dome_sub"] = arm(ok=True, end=0.3)
    assert CS.answer(arms, bands, order)["edge_like"] == ["dome_sub"] and CS.answer(arms, bands, order)["answer"] == "no"
    arms["dome_sub"]["footprint"]["end_pct"] = 0.31
    assert CS.answer(arms, bands, order)["answer"] == "passes" and CS.answer(arms, bands, order)["arm"] == "dome_sub"


def test_footprint_check_ranks_electrodes_by_ring_and_reads_edge_or_covered():
    FC = load("footprint_check")
    S_ = load("structure_organoid")
    assert FC.ring_of(S_.FS_XY).tolist() == [1, 2, 0, 1, 1, 0, 2, 1]
    assert FC.percentiles(np.array([5.0, 0.0, 1.0, 1.0])).tolist() == [1.0, 0.0, 0.5, 0.5]
    ring = FC.ring_of(S_.FS_XY)
    quiet_ends = np.array([3.0, 0.01, 4.0, 2.0, 5.0, 6.0, 0.02, 1.0])
    recs = [(f"u{i}", quiet_ends * (1 + i / 100)) for i in range(12)]
    s = FC.summary(recs, ring, FC.FOOT | {"shuffles": 500})
    assert s["rings"]["end"]["mean_percentile"] == 0.071 and s["end_p"] < 0.01 and s["quietest_is_end"] == [12, 12]
    assert s["rings"]["end"]["active"] == 0.0 and s["rings"]["centre"]["active"] == 1.0
    flat = [(f"u{i}", np.arange(8.0)[np.random.default_rng(i).permutation(8)]) for i in range(40)]
    assert 0.3 < FC.summary(flat, ring, FC.FOOT | {"shuffles": 200})["rings"]["end"]["mean_percentile"] < 0.7

    def r(end, p):
        return {"rings": {"end": {"mean_percentile": end}}, "end_p": p}

    assert FC.answer({"fs369": r(0.2, 0.001), "tum": r(0.3, 0.005)}) == "edge"
    assert FC.answer({"fs369": r(0.2, 0.02), "tum": r(0.3, 0.005)}) == "mixed"
    assert FC.answer({"fs369": r(0.45, 0.5), "tum": r(0.4, 0.3)}) == "covered"


def test_kick_check_matches_cells_on_kick_size_and_reads_kick_or_clustering():
    K = load("kick_check")
    assert K.near(100, 124, 1.25) and not K.near(100, 126, 1.25) and K.near(0, 0, 1.25) and not K.near(0, 1, 1.25)
    ref = [(100, 18, 20, 0, 80), (200, 10, 20, 0, 160), (400, 4, 20, 0, 450)]
    m = K.matched([(110, 9, 20, 0, 80), (30, 1, 20, 0, 80), (900, 0, 20, 0, 450)], ref)
    assert m["coverage"] == round(20 / 60, 3) and m["expected"] == 0.9 and m["gap"] == -0.45
    assert m["below_control"] == [20, 0.05] and m["above_control"] == [20, 0.0]
    m = K.matched([(110, 18, 20, 0, 80), (180, 10, 20, 0, 160), (210, 12, 20, 0, 160)], ref)
    assert m["coverage"] == 1.0 and m["expected"] == round((18 + 10 + 10) / 60, 3) and m["gap"] == round(2 / 60, 3)

    def g(gap, cov=1.0):
        return {"gap": gap, "coverage": cov}

    assert K.answer({"a/all8": g(0.05), "a/single": g(-0.08), "b/all8": g(0.3, 0.4)})["answer"] == "kick"
    assert K.answer({"a/all8": g(-0.2), "b/all8": g(-0.15)})["answer"] == "clustering"
    assert K.answer({"a/all8": g(-0.2), "b/all8": g(0.0)})["answer"] == "mixed"
    assert K.answer({"a/all8": g(-0.2), "b/all8": g(0.0, 0.49)})["answer"] == "not comparable"
    hit = np.array([True, False, True, True, False, False, False, False, True, False])
    p = {"single": {"hit": hit, "early": ~hit, "q": np.full(10, 400)}}
    kick = {"single": [[5, 0, 0, 0, 0, 0, 0, 0], [7] * 8], "single_top_group": [[4] * 8, [7] * 8]}
    cs = K.cells_of(kick, p, 0, "single")
    assert cs[0] == (5, 2, 2, 0, 0) and cs[1] == (0, 0, 2, 2, 1) and len(cs) == 8 and sum(c[2] for c in cs) == 10
    assert K.cells_of(kick, p, 0, "single", top=True)[0][0] == 4


def test_burst_episodes_local_variation_drift_surrogate_and_size_against_gaps():
    RD = load("burst_readiness")
    assert RD.lv_terms(np.arange(5) * 10.0).tolist() == [0.0, 0.0, 0.0] and len(RD.lv_terms([1.0, 2.0])) == 0
    ev, risk = RD.hazard([(np.array([0.0, 5.0, 30.0]), 50.0)], (0.0, 10.0, 20.0, np.inf))
    assert ev.tolist() == [1.0, 0.0, 1.0] and risk.tolist() == [25.0, 20.0, 5.0]
    assert RD.sign_p(5, 5) == 2 / 32 and RD.sign_p(0, 0) is None and RD.sign_p(2, 4) == 1.0
    st9 = np.array([0.0, 3, 6, 50, 53, 100, 103, 106, 200])
    ep = RD.episodes_of({"st": st9, "en": st9 + 1.0, "size": np.arange(9.0)}, 20.5)
    assert [(p["n"], p["before"], p["after"]) for p in ep] == [(2, 43.0, 46.0), (3, 46.0, 93.0)]
    sz, gb, ga, du = RD.silences({"st": st9[:4], "en": st9[:4] + np.array([1.0, 2.0, 0.5, 1.0]), "size": np.arange(4.0)})
    assert sz.tolist() == [1.0, 2.0] and gb.tolist() == [2.0, 1.0] and ga.tolist() == [1.0, 43.5] and du.tolist() == [2.0, 0.5]
    rng = np.random.default_rng(0)
    st = np.sort(rng.uniform(0, 1700, 60))
    s2, e2 = RD.drift_surrogate(st, st + 1.0, 1800.0, rng)
    assert len(s2) == 60 and np.allclose(e2 - s2, 1.0) and s2.min() >= 0 and e2.max() <= 1800.0 and (np.diff(s2) >= 1.0).all()
    e = RD.EPISODE | {"surrogates": 60}

    def rec(starts, size=None):
        starts = np.asarray(starts, float)
        return {"st": starts, "en": starts + 1.0, "size": np.ones(len(starts)) if size is None else size, "dur_s": 1800.0}

    drift = []
    for k in range(6):
        r = np.random.default_rng(10 + k)
        t = np.sort(r.uniform(0, 1800, 4000))
        keep = r.random(4000) < (0.15 + 0.85 * (np.sin(t / 1800 * 2 * np.pi) > 0)) * 0.02
        drift.append(rec(t[keep][np.r_[True, np.diff(t[keep]) > 1.5]]))
    episodic = []
    for k in range(6):
        r = np.random.default_rng(20 + k)
        heads = np.cumsum(r.exponential(90.0, 30)) + 10
        t = np.sort(np.concatenate([h + 3.0 * np.arange(5) for h in heads[heads < 1780]]))
        episodic.append(rec(t))
    d, c = RD.episode_summary(drift, 0, e), RD.episode_summary(episodic, 1, e)
    assert d["cv"]["real"] > 1.0 and not d["short_gaps"]["beyond_drift"] and abs(d["lv"]["real"] - 1.0) < 0.2
    assert c["short_gaps"]["beyond_drift"] and c["episodes"]["bursts_per_episode"][1] == 5
    assert c["consecutive_gaps_r"]["real"] > c["consecutive_gaps_r"]["drift_q"][1] and c["lv"]["recordings_above_drift"] == 3
    tired = []
    for k in range(6):
        r = np.random.default_rng(30 + k)
        t = np.cumsum(r.exponential(20.0, 80))
        t = t[t < 1790]
        size = np.r_[50.0, 10.0 + np.diff(t) + r.normal(0, 1, len(t) - 1)]
        tired.append(rec(t, size))
    f = RD.episode_summary(tired, 2, e)
    assert f["size_vs_gap"]["r_before"][1] > 0.8 and abs(f["size_vs_gap"]["r_after"][1]) < 0.3
    assert RD.episode_verdict(f, e)["burst_tied_fatigue"] and not RD.episode_verdict(d, e)["burst_tied_fatigue"]
    assert d["drift_checks"][0]["sigma_s"] == 60.0 and len(d["drift_checks"][0]["hazard_ratio"]) == 5


def test_ignite_timing_pools_sums_and_splits_neurons_by_late_burst():
    G = load("refit_grouped")
    well = {"threshold": 40.0, "random": 0.0, "late": [50, 10],
            "by_charge": {"80": {"rested": [1, 2], "short": [0, 0], "hit": [1, 2.0, 1.0, 0, 0, 0], "miss": [1, 0.5, 0.1, 0, 0, 0]}}}
    row = {"proto": {"ignite": {"sweep": [80, 80], "single_pc": 400, "single_n": 1}},
           "ignite": {"all8": {"wells": [well, None], "neurons": [[[1, 2, 3, 4, 5, 10, 20], [9] * 7], [[0] * 5 + [2, 0], [9] * 7]],
                               "n_exc": 40}}}
    real = [{"kind": "all8", "organoids": [{"by_charge": {"80": {"hit": None, "miss": [2, 1.0, 0.4, 0, 0, 0]}}}, None]}]
    r = G.timing_reading(row, real)["all8"]["80"]
    assert r["model_hit"] == [1, 2.0, 1.0, 0, 0, 0] and r["real_hit"] is None and r["real_miss"] == [2, 0.5, 0.2, 0, 0, 0]
    assert r["neurons_hit"] == {"n": 1, "fired_0_50": 0.25, "fired_50_300": 0.5, "spikes_per_neuron": [0.025, 0.05, 0.075, 0.1, 0.125]}
    assert r["neurons_miss"]["n"] == 1 and r["neurons_miss"]["fired_0_50"] == 0.05
    old = {"seed": 3, "wall_s": 1.0, "ignite": {"all8": {"wells": [{k: v for k, v in well.items()} | {"bins": [[1]]}, None]}}}
    new = {"seed": 3, "wall_s": 2.0, "ignite": {"all8": {"wells": [well, None], "neurons": []}}}
    assert G.same_rows(new, old) and not G.same_rows(new | {"seed": 4}, old) and not G.same_rows(new, None)
    assert not G.same_rows({"seed": 3, "ignite": {"all8": {"wells": [well | {"late": [50, 11]}, None]}}}, old)


def test_ignite_reading_pools_matching_charges_and_flags_against_real():
    G = load("refit_grouped")
    w = {"random": 0.02, "by_charge": {"80": {"rested": [5, 10], "short": [0, 0]}}}
    ws = {"random": 0.03, "by_charge": {"400": {"rested": [3, 20], "short": [0, 0]}}}
    rows = [{"ignite": {"all8": {"wells": [w, None]}, "single": {"wells": [ws]}}}]
    real = [{"kind": "all8", "organoids": [{"random": 0.05, "by_charge": {"80": {"rested": [1, 10], "short": [0, 0]}}}, None]},
            {"kind": "single", "organoids": [{"random": 0.04, "by_charge": {"400": {"rested": [0, 16], "short": [2, 40]},
                                                                           "200": {"rested": [3, 3], "short": [0, 9]}}}]}]
    r = G.ignite_reading(rows, real)
    assert r["all8"]["model"] == {"80": [5, 10, 0.5]} and r["all8"]["model_wells"] == [1, 2]
    assert r["all8"]["real"] == {"80": {"share": [1, 10, 0.1], "organoid_max": 0.1}} and r["all8"]["real_random"] == [0.05, 0.05]
    assert r["all8"]["model_above_every_organoid_day"] == {"80": True}
    assert r["single"]["real_all"] == [0, 16, 0.0] and r["single"]["real_upper95"] == 0.194
    assert r["single"]["model_all"] == [3, 20, 0.15] and r["single"]["model_above_real"] is False
    assert abs(G.wilson_upper(0, 32) - 0.107) < 0.001


def test_refit_grouped_loss_from_measures_equals_the_observed_loss():
    F, G = load("fit_organoid"), load("refit_grouped")
    fit, tg = _fit_refs(F)[0], _grouped_targets()
    spont = {"rate_hz_median": 3.1, "burst_rate_per_min": 0.95, "burst_duration_ms_median": 335.0, "ibi_cv": 0.67, "spikes_in_bursts": 0.4}
    for same, other, excess in (((1.8, 1.86, 1.18, 1.43), (0.05, 0.05), 3.8), ((4.0, 0.2, -0.05, 2.5), (0.3, 0.02), -1.0)):
        row = _grouped_row(G, {}, spont, same, other, excess)
        m = {k: np.array([G.measure_of(row, k)]) for k in G.MEASURES}
        s_, ev = G.loss_parts(m, fit, tg)
        assert np.isclose(s_[0] + ev[0], G.observed_loss([row], fit, tg)["loss"], atol=1e-4)
    mid = G.observed_loss([_grouped_row(G, {}, spont, (1.82, 1.86, 9.0, 9.0), (0.1, 0.0), 3.825)], fit, tg)
    assert max(mid["evoked_terms"]) < 1e-6 and len(mid["evoked_terms"]) == 5 and mid["times_real"][G.FAST] == 1.0
    assert np.isclose(G.ratio_term(1.82 * 1.5, 1.55, 2.09), 0.25) and np.isclose(G.ratio_term(1.82 / 1.5, 1.55, 2.09), 0.25)
    assert G.other_term(0.1) == 0.0 and np.isclose(G.other_term(0.2), 1.0) and G.other_term(0.9) == F.MISSING
    assert G.ratio_term(-0.5, 1.55, 2.09) == F.MISSING and G.ratio_term(1.82 * 5.5, 1.55, 2.09) == F.MISSING
    assert G.ratio_term(1.82 * 4.5, 1.55, 2.09) < F.MISSING
    quiet = {k: np.array([G.measure_of(_grouped_row(G, {}, spont, (1.8,) * 4, (0.05,) * 2, 3.8), k)]) for k in G.MEASURES}
    quiet["burst_rate_per_min"] = np.array([np.log(0.0 + G.R.SHIFT["burst_rate_per_min"])])
    assert G.loss_parts(quiet, fit, tg)[0][0] > 2 * F.MISSING / 5
    assert G.measure_of({"rejected": "x", "check_hz": 60.0}, "electrode_rate") == np.log(60.0)
    assert G.measure_of({"rejected": "x", "check_hz": 60.0}, f"same_{G.FAST}") is None


def test_refit_grouped_gate_and_pretest_answer_need_every_part():
    F, G = load("fit_organoid"), load("refit_grouped")
    fit, tg = _fit_refs(F)[0], _grouped_targets()
    good = {k: v["median"] for k, v in fit.items()}

    def runs(n_bad=5, spont=good, same=(1.8, 1.86, 1.2, 1.4), other=(0.05, 0.05), **kw):
        ok = [_grouped_row(G, {}, good, (1.8, 1.86, 1.2, 1.4), (0.05, 0.05), 3.8) | {"seed": s_} for s_ in range(5 - n_bad)]
        return ok + [_grouped_row(G, {}, spont, same, other, 3.8, **kw) | {"seed": s_} for s_ in range(5 - n_bad, 5)]

    r = G.gate(runs(), fit, tg)
    assert r["pass"] and r["organoids"] == 20 and r["wires_kept"] == 20 and r["rule"]["met"] == 5
    assert set(r["rule"]["parts"]) == {f"other_{G.FAST}", f"other_{G.SLOW}", f"same_{G.FAST}", "wires_200", "in_group_200"}
    assert not G.gate(runs(other=(0.15, 0.05)), fit, tg)["parts"]["structure_rule"]
    bad = G.gate(runs(same=(3.0, 1.86, 1.2, 1.4)), fit, tg)
    assert bad["parts"]["structure_rule"] and not bad["parts"]["real_strength"] and not bad["pass"]
    assert not G.gate(runs(3, spont=good | {"spikes_in_bursts": 0.9}), fit, tg)["parts"]["spontaneous"]
    assert G.gate(runs(2, spont=good | {"spikes_in_bursts": 0.9}), fit, tg)["parts"]["spontaneous"]
    assert not G.gate(runs(1, spont=good | {"burst_rate_per_min": 0.0}), fit, tg)["parts"]["spontaneous"]
    two = G.gate(runs(2, keeps=False), fit, tg)
    assert two["wires_kept"] == 12 and not two["parts"]["wires"] and two["rule"]["parts"]["wires_200"]
    assert not G.gate(runs(2, whole=True), fit, tg)["parts"]["groups"]
    assert not G.gate(runs(kinds=("same", "cross")), fit, tg)["parts"]["structure_rule"]
    assert not G.gate(runs() + [{"rejected": "rate"}], fit, tg)["pass"]
    assert G.strength_of({"same": {G.FAST: None, G.SLOW: 1.8}}, tg) == {"ratio": None, "real": False}
    two_runs = runs()[:2]
    a = G.arm_reading(two_runs, fit, tg)
    assert a["answer"] and a["bursting_organoids"] == 8 and a["replay_vs_train_800pc"] == 0.389 and a["counts"][G.FAST] == 200
    quiet = [_grouped_row(G, {}, good | {"burst_rate_per_min": 0.0}, (1.8, 1.86, 1.2, 1.4), (0.05, 0.05), 3.8)] * 2
    assert not G.arm_reading(quiet, fit, tg)["answer"]
    assert not G.arm_reading([_grouped_row(G, {}, good, (1.8, 1.86, 1.2, 1.4), (0.12, 0.05), 3.8)] * 2, fit, tg)["answer"]


def test_refit_grouped_proposals_are_spaced_and_one_leaves_the_best_family():
    F, G = load("fit_organoid"), load("refit_grouped")
    fit, tg = _fit_refs(F)[0], _grouped_targets()
    rng = np.random.default_rng(2)
    rows = []
    for u in rng.random((60, len(G.SPACE))):
        d = np.linalg.norm(u - 0.5)
        spont = {k: v["median"] * (1 + d) for k, v in fit.items()}
        rows.append(_grouped_row(G, G.params_of(u, {}), spont, (1.8 * (1 + d), 1.86, 1.2, 1.4), (0.05 * (1 + d), 0.05), 3.8)
                    | {"name": f"s{len(rows):03d}"})
    st = G.SMOKE | dict(per_round=4, explore=1)
    models = G.fit_models(rows, 40, {})
    assert set(models) == set(G.MEASURES)
    pts = G.propose(models, rows, st, 0, fit, tg)
    assert pts.shape == (4, len(G.SPACE)) and pts.min() >= 0 and pts.max() <= 1
    assert min(np.linalg.norm(a - b) for i, a in enumerate(pts) for b in pts[i + 1:]) >= st["spacing"]
    assert np.array_equal(pts, G.propose(models, rows, st, 0, fit, tg))
    seen = np.array([G.unit_of(r["params"]) for r in rows])
    best = seen[np.argmin(np.linalg.norm(seen - 0.5, axis=1))]
    assert np.linalg.norm(pts[-1] - best) >= st["family"]
    top = G.choose_confirm(models, rows, st | {"confirm": 3}, fit, tg)
    assert len(top) == 3 and top[0]["posterior_loss"] <= top[-1]["posterior_loss"]


def test_replay_tapes_record_neuron_spikes_and_stop_on_a_different_run():
    from types import SimpleNamespace

    import pytest
    import torch

    RP = load("replay_page")
    ref = np.array([[1, 0], [0, 2], [1, 2]])
    tape = RP.GroupTape([1], 3, 2, 2, 2, ref, 2, 6)
    steps = [[0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 1], [1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0],
             [0, 0, 0, 0, 0, 1], [1, 0, 1, 0, 1, 0], [0, 0, 0, 1, 0, 0]]
    for s in steps:
        tape(torch.tensor(s, dtype=torch.float32))
    tape.flush()
    t, i = RP.flat(tape.t, tape.i)
    assert t.tolist() == [0, 1, 1, 4, 4, 5, 6, 7] and i.tolist() == [0, 1, 2, 0, 1, 2, 1, 0]
    assert tape.done == 3
    bad = RP.GroupTape([1], 3, 2, 2, 2, ref + np.array([[0, 0], [0, 0], [0, 1]]), 2, 6)
    with pytest.raises(RP.GuardFail):
        for s in steps:
            bad(torch.tensor(s, dtype=torch.float32))
        bad.flush()
    culture = SimpleNamespace(cfg=SimpleNamespace(n_neurons=2, wells=2, dt_ms=0.5), n=4, device="cpu",
                              excitatory=torch.tensor([True, False, True, True]))
    dev = SimpleNamespace(culture=culture, last_raster=torch.tensor([[1, 1, 0, 1], [1, 0, 1, 1]], dtype=torch.bool))
    rt = RP.RiseTape({"quiet_per_ms": np.array([[2, 3]])}, [(0, 1, "quiet_per_ms")])
    rt(10.0, dev)
    rt(11.0, dev)
    assert rt.t0 == 10.0 and rt.calls == 2 and rt.t[0].tolist() == [20, 20, 20, 21, 21, 21] and rt.i[1].tolist() == [0, 1, 3, 0, 2, 3]
    with pytest.raises(RP.GuardFail):
        RP.RiseTape({"quiet_per_ms": np.array([[2, 2]])}, [(0, 1, "quiet_per_ms")])(10.0, dev)
    assert RP.rise_chunks({"quiet_s": 0.2}, {"gap_ms": 2000.0, "chunk_ms": 1000.0}, 1) == [
        (0, 100, "quiet_per_ms"), (100, 200, "quiet_per_ms"), (0, 1000, "sweep_per_ms"), (1000, 2000, "sweep_per_ms")]


def test_spikehub_fetch_openapi_audit_verify_and_api_budget(tmp_path):
    import io
    import json
    import urllib.error
    import pytest

    SH = load("spikehub_fetch")
    assert SH.format_ns(SH.parse_ns("2026-09-17T11:17:00.000000123Z")) == "2026-09-17T11:17:00.000000123Z"
    assert SH.format_ns(SH.parse_ns("2026-09-17T11:17:00Z")) == "2026-09-17T11:17:00Z"

    class _Resp:
        def __init__(self, status: int, data: bytes):
            self.status = status
            self._data = data

        def read(self) -> bytes:
            return self._data

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    life_rows = [
        {"time": "2026-09-17T00:00:00Z", "kind": "spike-count", "series": "0", "edge": None, "value": 80.0},
        {"time": "2026-09-17T00:10:00Z", "kind": "spike-count", "series": "0", "edge": None, "value": 100.0},
        {"time": "2026-09-17T00:20:00Z", "kind": "spike-count", "series": "0", "edge": None, "value": 120.0},
        {"time": "2026-09-17T00:30:00Z", "kind": "spike-count", "series": "0", "edge": None, "value": 200.0},
        {"time": "2026-09-17T00:40:00Z", "kind": "spike-count", "series": "0", "edge": None, "value": 90.0},
        {"time": "2026-09-17T00:50:00Z", "kind": "spike-count", "series": "0", "edge": None, "value": 60.0},
        {"time": "2026-09-17T00:30:00Z", "kind": "triggers", "series": "2", "edge": "rising", "value": 5},
        {"time": "2026-09-17T00:30:00Z", "kind": "triggers", "series": "2", "edge": "falling", "value": 5},
    ]
    life_doc = {
        "meta": {
            "version": 1, "exp_name": "fs999", "start": "2026-09-17T00:00:00Z", "stop": "2026-09-17T01:00:00Z",
            "recording_start": "2026-09-17T00:00:00Z", "recording_end": "2026-09-17T01:00:00Z",
            "resolution_seconds": 600, "row_count": len(life_rows), "trigger_count": 5,
            "saved_at": "2026-09-30T11:20:00Z", "immutable": True, "status": "FAIL",
            "elab_experiment_id": "999", "mea_type": "4x8", "neurotransmitters": [],
        },
        "data": life_rows,
    }
    calls = []

    class _Opener:
        def open(self, req, timeout=None):
            url = req.full_url
            calls.append((req.get_method(), url, req.get_header("Authorization")))
            if url.endswith("/openapi.json"):
                return _Resp(200, json.dumps({"openapi": "3.1.0", "info": {"version": "0.1.0"},
                                              "paths": {"/api/v1/experiments": {}}}).encode())
            if "/api/v1/experiments/fs999/spike-events?" in url:
                assert req.get_header("Authorization") == "Bearer k_paid"
                if "start=2026-09-17T00%3A00%3A00Z&stop=2026-09-17T00%3A05%3A00Z" in url:
                    body = json.dumps({"error": {"code": "query_too_large", "message": "too big",
                                                 "details": {"suggested_interval": {"start": "2026-09-17T00:00:00Z",
                                                                                    "stop": "2026-09-17T00:02:30Z"}}}}).encode()
                    raise urllib.error.HTTPError(url, 422, "Unprocessable", {}, io.BytesIO(body))
                return _Resp(200, json.dumps({"data": [{"time": "2026-09-17T00:00:01Z", "channel": 0, "max_amplitude": -50.0}],
                                              "meta": {"row_count": 1}}).encode())
            if "/api/v1/experiments/fs999/info" in url:
                body = json.dumps({"error": {"code": "api_access_denied", "message": "denied", "details": {}}}).encode()
                raise urllib.error.HTTPError(url, 403, "Forbidden", {}, io.BytesIO(body))
            raise AssertionError(url)

    client = SH.SpikeHubClient(base="https://example.test", opener=_Opener(), sleep_fn=lambda _: None)
    spec_info = SH.fetch_openapi(client, tmp_path)
    assert spec_info["openapi_version"] == "3.1.0" and spec_info["paths"] == ["/api/v1/experiments"]
    SH.write_atomic(tmp_path / "experiments.json", json.dumps({
        "data": [{"exp_name": "fs999", "mea_type": "4x8", "neurotransmitters": [], "trigger_count": 5}],
        "meta": {"enabled": True, "row_count": 1, "offset": 0, "limit": 100},
    }).encode())
    SH.write_atomic(tmp_path / "lifetimes/fs999.json", json.dumps(life_doc).encode())
    audit = SH.build_audit(tmp_path)
    assert audit["inconsistencies"] == {}
    assert audit["schema_inventory"]["experiment_count"] == 1
    assert audit["experiments"][0]["coverage"]["quiet_buckets"] == 3
    assert audit["experiments"][0]["triggers"]["rising_sum"] == 5
    assert audit["experiments"][0]["activity"]["overall_max_spm"] == 200.0
    assert audit["experiments"][0]["activity"]["overall_max_type"] == "trigger"

    man = SH.fetch_api(client, "k_paid", tmp_path, "spike-events", experiment="fs999",
                       start="2026-09-17T00:00:00Z", stop="2026-09-17T00:05:00Z", channels=[0], max_calls=5)
    assert man["calls_used"] == 3 and len(man["chunks"]) == 2
    assert "k_paid" not in (tmp_path / "api/manifest_spike-events_fs999.json").read_text()
    v = SH.verify_manifest(tmp_path)
    assert v["ok"] and v["checked"] == 3 and v["experiments"] == 1
    (tmp_path / "api/fs999/spike-events/chunk_0000.json").write_bytes(b"{}")
    assert not SH.verify_manifest(tmp_path)["ok"]

    with pytest.raises(SH.SpikeHubError) as e_403:
        SH.fetch_api(client, "k_demo", tmp_path, "info", experiment="fs999", max_calls=2)
    assert e_403.value.status == 403 and e_403.value.code == "api_access_denied"
    with pytest.raises(SH.SpikeHubError) as e_cap:
        SH.fetch_api(client, "k_paid", tmp_path, "spike-events", experiment="fs999",
                     start="2026-09-17T00:00:00Z", stop="2026-09-17T00:10:00Z", max_calls=1)
    assert e_cap.value.code == "call_budget_reached"


def test_tier1_v2_scoring_and_keys():
    T1 = load("tier1_v2")
    D = load("drift_organoid")
    assert T1.ARM_NAME == "m1_r155" and T1.SEEDS == (0, 1) and set(T1.RULES) == {"mult_istdp_g", "rev_istdp_g"}
    mk0 = T1.map_stem(T1.ARM_NAME, T1.ARM_PARAMS, 0, T1.PROTO, {})
    assert mk0 != T1.map_stem(T1.ARM_NAME, T1.ARM_PARAMS, 1, T1.PROTO, {})
    rk0 = T1.run_stem("long", T1.ARM_NAME, T1.ARM_PARAMS, "mult_istdp_g", T1.PLAST_CFGS["mult_istdp_g"], 0, T1.PROTO, {})
    assert rk0 != T1.run_stem("unstim", T1.ARM_NAME, T1.ARM_PARAMS, "mult_istdp_g", T1.PLAST_CFGS["mult_istdp_g"], 0, T1.PROTO, {})
    assert rk0 != T1.run_stem("long", T1.ARM_NAME, T1.ARM_PARAMS, "rev_istdp_g", T1.PLAST_CFGS["rev_istdp_g"], 0, T1.PROTO, {})

    rng = np.random.default_rng(7)
    M = rng.uniform(0.02, 0.05, (8, 56))
    M[4:, :6] *= 1.5
    P = np.zeros((8, 56), bool)
    P[:, :12] = True
    site = np.zeros(56, bool)
    site[:4] = True
    assert T1.connectivity_with_mask(M, P.all(0), site) == D.connectivity_change(M, P, site)

    G0 = np.zeros((8, 8))
    SE0 = np.full((8, 8), 0.02)
    G0[0, 1], G0[2, 3], G0[4, 5] = 0.5, 0.6, 0.4
    G1 = G0.copy()
    G1[0, 1] = 0.8
    ev = T1.evoked_change(G0, SE0, G1, SE0, [0, 2])
    assert ev["persisting"] == 3 and abs(ev["frac_changed"] - 1 / 3) < 1e-6 and ev["frac_site"] == 0.5

    def org_60(rate=1.0, own=(0.8, 0.7), cross=(0.02, 0.02)):
        g = np.tile(np.array([[own[0], cross[0]], [cross[1], own[1]]]), (60, 1, 1))
        return {"well": 0, "quad": {"enc": [0, 1], "dec": [2, 3]}, "rate_ratio_60s": [rate] * 60, "gain_60s": g.tolist()}

    maps = {0: {"quads": [{"enc": [0, 1], "dec": [2, 3]}] * 4}, 1: {"quads": [{"enc": [0, 1], "dec": [2, 3]}] * 4}}
    offs = {s: {"runaway": False, "organoids": [org_60(1.0) for _ in range(4)]} for s in (0, 1)}
    good = {s: {"runaway": False, "organoids": [org_60(1.1, (0.9, 0.8), (0.03, 0.02)) for _ in range(4)]} for s in (0, 1)}
    bad = {s: {"runaway": False, "organoids": [org_60(1.1, (0.2, 0.8), (0.03, 0.02)) for _ in range(4)]} for s in (0, 1)}
    hc_good = T1.score_hour_core(good, offs, maps)
    hc_bad = T1.score_hour_core(bad, offs, maps)
    assert hc_good["pass"] and hc_good["passing"] == 8 and hc_good["all_blocks_passing"] == 8
    assert not hc_bad["pass"] and hc_bad["passing"] == 0

    def wrow(ee_gt10=0.15, ie_end=1.18, ie_mid=1.16):
        tr = [{"min": m + 1, "ie_ratio": ie_mid if m < 40 else ie_end, "ee_gt10": ee_gt10} for m in range(60)]
        snap = {"ee_ratio": 1.01, "ee_gt10": ee_gt10, "ee_p90": 0.14, "ie_ratio": ie_end, "ie_p99": 5.0, "ie_cap": 0.001}
        return {"weights": {"after_pre": snap, "after_task": snap, "final": snap}, "task_trace": tr}

    assert T1.score_weights({0: wrow(), 1: wrow()})["ok"]
    assert not T1.score_weights({0: wrow(ie_mid=1.10, ie_end=1.25), 1: wrow()})["ok"]
    assert not T1.score_weights({0: wrow(ee_gt10=0.01), 1: wrow(ee_gt10=0.01)})["ok"]


def test_tier2_v2_scoring_and_keys():
    T2 = load("tier2_v2")
    assert T2.ARM_NAME == "m1_r155" and T2.SEEDS == (0, 1) and set(T2.RULES) == {"rev_istdp_g", "mult_istdp_g"}
    assert T2.stem_2a("rev_istdp_g", T2.PLAST_CFGS["rev_istdp_g"], 0, 0, T2.PROTO_2A, {}) != T2.stem_2a(
        "rev_istdp_g", T2.PLAST_CFGS["rev_istdp_g"], 1, 0, T2.PROTO_2A, {})
    assert T2.stem_2b("mult_istdp_g", T2.PLAST_CFGS["mult_istdp_g"], "ltp_pair", 0, 0, T2.PROTO_2B, {}) != T2.stem_2b(
        "mult_istdp_g", T2.PLAST_CFGS["mult_istdp_g"], "ltd_pair", 0, 0, T2.PROTO_2B, {})
    assert T2.stem_2c("rev_istdp_g", T2.PLAST_CFGS["rev_istdp_g"], "shahaf", 0, T2.PROTO_2C, {}) != T2.stem_2c(
        "rev_istdp_g", T2.PLAST_CFGS["rev_istdp_g"], "random_shahaf", 0, T2.PROTO_2C, {})

    assert T2.pair_stim_spec("mult_istdp_g", "ltp_pair", 1, 2, 0.5, 500.0) == ([1, 2], [0.0, 10.0], [0.5, 0.5])
    assert T2.pair_stim_spec("rev_istdp_g", "ltp_pair", 1, 2, 0.5, 500.0) == ([2, 1], [0.0, 12.0], [0.5, 0.5])
    assert T2.pair_stim_spec("rev_istdp_g", "ltd_pair", 1, 2, 0.5, 500.0) == ([1, 2], [0.0, 12.0], [0.5, 0.5])
    assert T2.pair_stim_spec("rev_istdp_g", "unpaired", 1, 2, 0.5, 500.0) == ([1, 2], [0.0, 500.0], [0.5, 0.5])

    seq = T2.oddball_seq(300, 6, 0, 0)
    assert len(seq) == 300 and int((seq == 0).sum()) == 250 and int((seq == 1).sum()) == 50
    assert abs(T2.ssa_index([0.5, 1.0], [1.0, 0.5]) - (1.0 / 3.0)) < 1e-9
    assert abs(T2.ssa_index([1.0, 0.5], [1.0, 0.5])) < 1e-9

    def mk2a(on_std, on_dev, po_std, po_dev):
        r0 = {"runaway": False, "weights": {"ee_gt10": 0.1, "ie_ratio": 1.05},
              "online_dec": [[on_std, on_dev]] * 4, "post_dec": [[po_std, po_dev]] * 4,
              "online_all7": [[on_std, on_dev]] * 4, "post_all7": [[po_std, po_dev]] * 4}
        r1 = {"runaway": False, "weights": {"ee_gt10": 0.1, "ie_ratio": 1.05},
              "online_dec": [[on_dev, on_std]] * 4, "post_dec": [[po_dev, po_std]] * 4,
              "online_all7": [[on_dev, on_std]] * 4, "post_all7": [[po_dev, po_std]] * 4}
        return {(0, 0): r0, (1, 0): r1, (0, 1): r0, (1, 1): r1}

    s2a = T2.score_2a({"off": mk2a(0.8, 0.82, 0.8, 0.8), "rev_istdp_g": mk2a(0.4, 0.9, 0.5, 0.85),
                       "mult_istdp_g": mk2a(0.8, 0.8, 0.8, 0.8)}, (0, 1))
    assert s2a["rev_istdp_g"]["pass"] and not s2a["mult_istdp_g"]["pass"]

    def mk2b(d_tgt, d_oth=0.0):
        out = {}
        for s in (0, 1):
            out[(0, s)] = {"runaway": False, "pre_dec": [[1.0, 1.0]] * 4, "post_dec": [[1.0 + d_tgt, 1.0 + d_oth]] * 4,
                           "pre_all7": [[1.0, 1.0]] * 4, "post_all7": [[1.0 + d_tgt, 1.0 + d_oth]] * 4}
            out[(1, s)] = {"runaway": False, "pre_dec": [[1.0, 1.0]] * 4, "post_dec": [[1.0 + d_oth, 1.0 + d_tgt]] * 4,
                           "pre_all7": [[1.0, 1.0]] * 4, "post_all7": [[1.0 + d_oth, 1.0 + d_tgt]] * 4}
        return out

    b_rows = {
        "off": {("ltp_pair", t, s): v for (t, s), v in mk2b(0.0).items()},
        "rev_istdp_g": ({("ltp_pair", t, s): v for (t, s), v in mk2b(0.25).items()}
                        | {("ltd_pair", t, s): v for (t, s), v in mk2b(-0.20).items()}
                        | {("unpaired", t, s): v for (t, s), v in mk2b(-0.02).items()}),
        "mult_istdp_g": ({("ltp_pair", t, s): v for (t, s), v in mk2b(0.0).items()}
                         | {("ltd_pair", t, s): v for (t, s), v in mk2b(0.0).items()}
                         | {("unpaired", t, s): v for (t, s), v in mk2b(0.0).items()}),
    }
    s2b = T2.score_2b(b_rows, (0, 1))
    assert s2b["rev_istdp_g"]["pass"] and not s2b["mult_istdp_g"]["pass"]

    def mk2c(b0, b1, r0, r1):
        return {"runaway": False, "blocks": [
            {"acc_late": [b0] * 4, "ret_acc": [r0] * 4, "score_late": [b0 - 0.5] * 4, "ret_score": [r0 - 0.5] * 4},
            {"acc_late": [b1] * 4, "ret_acc": [r1] * 4, "score_late": [0.5 - b1] * 4, "ret_score": [0.5 - r1] * 4},
        ]}

    c_rows = {
        "off": {(m, s): mk2c(0.5, 0.5, 0.5, 0.5) for m in T2.CL_MODES_FROZEN for s in (0, 1)},
        "rev_istdp_g": ({(m, s): mk2c(0.5, 0.5, 0.5, 0.5) for m in T2.CL_MODES_ACTIVE for s in (0, 1)}
                        | {("shahaf", s): mk2c(0.75, 0.70, 0.68, 0.65) for s in (0, 1)}),
        "mult_istdp_g": {(m, s): mk2c(0.9, 0.1, 0.9, 0.1) for m in T2.CL_MODES_ACTIVE for s in (0, 1)},
    }
    s2c = T2.score_2c(c_rows, (0, 1))
    assert s2c["rev_istdp_g"]["shahaf"]["pass"]
    assert not s2c["rev_istdp_g"]["coached"]["pass"]
    assert not s2c["mult_istdp_g"]["shahaf"]["pass"]


def test_tier2b_is_v2_rules_and_scoring():
    IS = load("tier2b_is_v2")
    assert set(IS.ARMS_IS) == {"mult_is3", "mult_is1", "rev_is3"}
    assert IS.pair_spec_is("mult_is3", "ltp_pair", 1, 2, 0.5, 500.0) == ([1, 2], [0.0, 10.0], [0.5, 0.5])
    assert IS.pair_spec_is("rev_is3", "ltp_pair", 1, 2, 0.5, 500.0) == ([2, 1], [0.0, 12.0], [0.5, 0.5])
    assert IS.pair_spec_is("rev_is3", "ltd_pair", 1, 2, 0.5, 500.0) == ([1, 2], [0.0, 12.0], [0.5, 0.5])
    assert IS.stem_stab("mult_is3", IS.PLAST_IS["mult_is3"], 0, IS.PROTO_STAB, {}) != IS.stem_stab(
        "mult_is1", IS.PLAST_IS["mult_is1"], 0, IS.PROTO_STAB, {})

    def mk2b(d_tgt, d_oth=0.0):
        w = {"ee_gt10": 0.08, "ie_ratio": 1.04, "ie_p99": 1.3}
        out = {}
        for s in (0, 1):
            out[(0, s)] = {"runaway": False, "weights": w, "pre_dec": [[1.0, 1.0]] * 4,
                           "post_dec": [[1.0 + d_tgt, 1.0 + d_oth]] * 4,
                           "pre_all7": [[1.0, 1.0]] * 4, "post_all7": [[1.0 + d_tgt, 1.0 + d_oth]] * 4}
            out[(1, s)] = {"runaway": False, "weights": w, "pre_dec": [[1.0, 1.0]] * 4,
                           "post_dec": [[1.0 + d_oth, 1.0 + d_tgt]] * 4,
                           "pre_all7": [[1.0, 1.0]] * 4, "post_all7": [[1.0 + d_oth, 1.0 + d_tgt]] * 4}
        return out

    rows = {
        "off": {("ltp_pair", t, s): v for (t, s), v in mk2b(0.0).items()},
        "mult_is3": ({("ltp_pair", t, s): v for (t, s), v in mk2b(0.30).items()}
                     | {("ltd_pair", t, s): v for (t, s), v in mk2b(-0.20).items()}
                     | {("unpaired", t, s): v for (t, s), v in mk2b(0.02).items()}),
        "mult_is1": ({("ltp_pair", t, s): v for (t, s), v in mk2b(-0.10).items()}
                     | {("ltd_pair", t, s): v for (t, s), v in mk2b(-0.30).items()}
                     | {("unpaired", t, s): v for (t, s), v in mk2b(0.0).items()}),
        "rev_is3": {},
    }
    sc = IS.score_2b_is(rows, (0, 1))
    assert sc["mult_is3"]["pass"] and not sc["mult_is1"]["pass"] and not sc["rev_is3"]["tested"]


def test_tier2c_fix_v2_rules_and_scoring():
    CF = load("tier2c_fix_v2")
    assert CF.ARMS_FIX == ("m03_is5", "m05_is5")
    for an in CF.ARMS_FIX:
        p = CF.PLAST_FIX[an]
        assert p["w_max_inh"] == 30.0 and p["min_scale"] == 1.0 and p["max_scale"] == 2.5
    assert CF.PROTO_2C_FIX["recover_s"] == 16.0
    assert CF.stem_stab("m03_is5", CF.PLAST_FIX["m03_is5"], 0, CF.TIS.PROTO_STAB, {}) != CF.stem_stab(
        "m05_is5", CF.PLAST_FIX["m05_is5"], 0, CF.TIS.PROTO_STAB, {})

    def mk2c(b0, b1, r0, r1, rs0=None, rs1=None):
        rs0 = (b0 - 0.5) * 4.0 if rs0 is None else rs0
        rs1 = (0.5 - b1) * 4.0 if rs1 is None else rs1
        return {"runaway": False, "weights": {"ee_gt10": 0.18, "ie_ratio": 1.08, "ie_p99": 1.8}, "blocks": [
            {"acc_late": [b0] * 4, "ret_acc": [r0] * 4, "score_late": [rs0] * 4, "ret_score": [rs0] * 4},
            {"acc_late": [b1] * 4, "ret_acc": [r1] * 4, "score_late": [rs1] * 4, "ret_score": [rs1] * 4},
        ]}

    rows = {
        "off": {("frozen_coached", s): mk2c(0.5, 0.5, 0.5, 0.5, 0.0, 0.0) for s in (0, 1)},
        "m03_is5": ({("coached", s): mk2c(0.68, 0.62, 0.66, 0.60, 1.2, -1.0) for s in (0, 1)}
                    | {("random_coached", s): mk2c(0.5, 0.5, 0.5, 0.5, 0.1, -0.1) for s in (0, 1)}
                    | {("none", s): mk2c(0.5, 0.5, 0.5, 0.5, 0.2, 0.1) for s in (0, 1)}),
        "m05_is5": ({("coached", s): mk2c(0.75, 0.45, 0.72, 0.48, 2.0, 0.2) for s in (0, 1)}
                    | {("random_coached", s): mk2c(0.5, 0.5, 0.5, 0.5, 0.0, 0.0) for s in (0, 1)}
                    | {("none", s): mk2c(0.5, 0.5, 0.5, 0.5, 5.0, -4.0) for s in (0, 1)}),
    }
    sc = CF.score_2c_fix(rows, (0, 1))
    assert sc["m03_is5"]["pass"] and sc["m03_is5"]["none_calm"]
    assert not sc["m05_is5"]["pass"] and not sc["m05_is5"]["none_calm"] and not sc["m05_is5"]["online_ok"]


def test_stage2a_scout_arms_ranking_and_go_gate():
    S2A = load("stage2a_scout_v2")
    assert len(S2A.ARMS_2A) == 6
    names = [nm for nm, _ in S2A.ARMS_2A]
    assert names == ["a1_contrast", "a2_window_axon", "a3_window_stp", "a4_soma_mod", "a5_soma_stp", "a6_axon_strong"]
    for nm, p in S2A.ARMS_2A:
        assert p["stim_mode"] in ("axon_p", "soma_p") and p["amp_d0_um"] >= 48.0
    assert S2A.cal_stem("a1_contrast", S2A.ARMS_2A[0][1], S2A.PROTO_CAL, {}) != S2A.cal_stem(
        "a2_window_axon", S2A.ARMS_2A[1][1], S2A.PROTO_CAL, {})

    def mk_card(inside, sf, ss, bhz, sg, core=True, rep=True, e014=0.14):
        vals = {"same_fast": sf, "same_slow": ss, "other_fast": 0.02, "other_slow": 0.02, "rest_ratio": 1.8,
                "wires": 0.75, "burst_hz": bhz, "rise_ms": 30.0, "within": 0.55, "single": sg,
                "small_all8": 0.12, "large_all8": 0.35, "local_share": 0.85}
        return {"score": {k: {"value": v, "in": True} for k, v in vals.items()},
                "verdict": {"inside": inside, "of": 19, "missed": {}, "unread": []},
                "invariants": {"core_ok": core, "passed": 6 if core else 4, "checks": {}},
                "reply_ok": rep, "neuron_reply": {"all8": {"large": {"e_frac_0_14": e014}}}}

    good = mk_card(17, 1.2, 1.5, 52.0, 0.06)
    weak = mk_card(13, 0.25, 0.42, 28.0, 0.13)
    assert S2A.rank_s0(good) > S2A.rank_s0(weak)
    assert S2A.go_gate_check(good, good, good)["pass"]
    assert not S2A.go_gate_check(good, weak, weak)["pass"]
    assert not S2A.go_gate_check(good, good, mk_card(17, 0.5, 1.5, 52.0, 0.06))["pass"]


def test_stage2ab_bracket_arms_and_gate():
    S2AB = load("stage2ab_bracket_v2")
    assert len(S2AB.ARMS_2AB) == 6
    for _, p in S2AB.ARMS_2AB:
        assert p["stim_mode"] == "axon_p" and 18.0 <= p["axon_reach_um"] <= 19.5 and p["inh_reach_scale"] < 0.65
    assert S2AB.PROTO_CAL_2AB["bm_hi"] == 2.4 and S2AB.PROTO_CAL_2AB["rate_hi"] == 2.7

    def mk(inside, sf, ss, sg=0.06):
        vals = {"same_fast": sf, "same_slow": ss, "other_fast": 0.02, "other_slow": 0.03, "rest_ratio": 1.85,
                "wires": 0.75, "burst_hz": 40.0, "rise_ms": 22.0, "within": 0.45, "single": sg,
                "small_all8": 0.04, "large_all8": 0.30, "local_share": 0.78}
        return {"score": {k: {"value": v, "in": True} for k, v in vals.items()},
                "verdict": {"inside": inside, "of": 19, "missed": {}, "unread": []},
                "invariants": {"core_ok": True, "passed": 6, "checks": {}},
                "reply_ok": True, "neuron_reply": {"all8": {"large": {"e_frac_0_14": 0.19}}}}

    ok = mk(17, 1.3, 1.9, 0.06)
    over = mk(17, 1.8, 3.1, 0.06)
    assert S2AB.go_gate_2ab(ok, ok, ok)["pass"] and S2AB.go_gate_2ab(ok, ok, ok)["strict_16_pass"]
    assert not S2AB.go_gate_2ab(over, over, over)["pass"]


def test_stage2b_polish_arms_and_plasticity_gate():
    S2B = load("stage2b_polish_v2")
    assert len(S2B.ARMS_2B) == 3
    for _, p in S2B.ARMS_2B:
        assert 450.0 <= p["ib_tau_dur_ms"] <= 500.0 and 0.0020 <= p["bridge"] <= 0.0022
        assert 0.20 <= p["tonic_spread"] <= 0.24 and p["tonic_exc"] >= 0.380
        assert 19.2 <= p["axon_reach_um"] <= 19.7
    for pn in S2B.NR_ARMS:
        cfg = S2B.PLAST_NR[pn]
        assert cfg["min_scale"] == 0.88 and cfg["max_scale"] == 2.5 and cfg["w_max_inh"] == 30.0
    mk2b = lambda dt: {"runaway": False, "weights": {"ee_gt10": 0.12, "ie_ratio": 1.04, "ie_p99": 1.5},  # noqa: E731
                       "pre_dec": [[1.0, 1.0]] * 4, "post_dec": [[1.0 + dt, 1.0]] * 4}
    mk2b1 = lambda dt: {"runaway": False, "weights": {"ee_gt10": 0.12, "ie_ratio": 1.04, "ie_p99": 1.5},  # noqa: E731
                        "pre_dec": [[1.0, 1.0]] * 4, "post_dec": [[1.0, 1.0 + dt]] * 4}
    rows = {("off", "ltp_pair", 0): mk2b(0.0), ("off", "ltp_pair", 1): mk2b1(0.0),
            ("is_nr2", "ltp_pair", 0): mk2b(0.6), ("is_nr2", "ltp_pair", 1): mk2b1(0.6),
            ("is_nr2", "unpaired", 0): mk2b(0.05), ("is_nr2", "unpaired", 1): mk2b1(0.05)}
    sc = S2B.score_2b_sanity(rows, "is_nr2")
    assert sc["tested"] and sc["ltp_ok"] and sc["ltp_mean"] == 0.6 and sc["ltp_pos_orgs"] == 4




