import sys

import numpy as np

from draw import RUNS, J, N, twin
from pace import ROOT, layout
from scenes import COM, HEARD, HOLDS, KINDS, RAR, SC


def on_screen():
    real, early, tuned, new = N["feat"], N["early"], N["tune"], N["new"]
    v3 = lambda p: J(f"v3_suite/{p}.json")  # noqa: E731
    pct = lambda d, *k: [round(d[x] * 100) for x in k]  # noqa: E731
    z, me = twin(), 4
    links = np.bincount(z["pre"], minlength=len(z["pos"]))
    on = np.flatnonzero(z["held"][:, HOLDS] > 0.5) / 2
    on = on[(on > 61000) & (on < 68600)]
    yield "6,000 cells in three groups", len(z["pos"]) == 6000 and len(set(z["cluster"])) == 3
    yield "0.9 mm wide", round(float(np.ptp(z["pos"][:, 0])) / 1000, 1) == 0.9
    yield "about 150 links, almost all in the own group", (
        round(links.mean() / 10) == 15 and np.mean(z["cluster"][z["pre"]] == z["cluster"][z["post"]]) > 0.99)
    yield "four in five drivers, one in four of them can stay on", (
        round(z["exc"].mean(), 2) == 0.8 and round((z["ib"][z["exc"]] > 0).mean() * 4) == 1)
    yield "switched on for 0.9 s", round((on[-1] - on[0]) / 1000, 1) == 0.9
    yield "hears 0.05 mm, 67 cells by one pulse", round(HEARD / 1000, 2) == 0.05 and len(z[f"lit{me}"]) == 67
    card = {f["feature"] for f in J("twin_card/card.json")["features"] if f["tier"] == "must"}
    yield "19 measurements: 9, 4 and 6", (
        [len(k) for k in KINDS.values()] == [9, 4, 6] and {f for k in KINDS.values() for f in k} == card)
    yield "early model 6 of 13", early["inside"] == 6 and 19 - len(early["unread"]) == 13
    yield "twin 18 and 17 of 19 on the tuning chips", (tuned["inside"], tuned["of"], N["tune2"]["inside"]) == (18, 19, 17)
    yield "twin 16 of 19 on new chips", (new["inside"], new["of"]) == (16, 19)
    yield "two new chips", len(J("stage2c_holdout_v2/stage2c_holdout.json")["hold_seeds"]) == 2
    yield "the three misses", {x for m in new["missed"].values() for x in m} == {"local_share", "join_ms", "same_fast"}
    yield "60 of 100 stay small, real at least 74", (
        round(new["vals"]["local_share"] * 100), round(real["local_share"]["p5"] * 100)) == (60, 74)
    yield "0.47 s to spread, real up to 0.44 s", (
        round(new["vals"]["join_ms"] / 1000, 2), round(real["join_ms"]["p95"] / 1000, 2)) == (0.47, 0.44)
    yield "quick reply too small", new["vals"]["same_fast"] < real["same_fast"]["p5"]
    yield "almost seven times too much", 6.5 < N["run_x"] < 7
    yield "weak pulse sets off all: 9 real", round(real["small_all8"]["median"] * 100) == 9
    yield "0 of 32 ran away, 26 passed", N["hour"] == (0, 26, 32)
    yield "about 1x for an hour", all(0.8 < x < 1.1 for o in N["hour_org"] for x in o["rel_blocks"])
    fails = [o for o in N["hour_org"] if not o["pass_core"]]
    yield "5 paths too weak, 1 mixed", (sum(not o["kept"] for o in fails), sum(not o["separate"] for o in fails)) == (5, 1)
    yield "two chips for three hours, calm", (N["long"]["runaways"], N["long"]["total_wells"], N["long"]["exploratory"]) == (0, 8, True)
    yield "reply 5.5 to 3.9, rare tap 4.8", (f"{COM[0]:.1f}", f"{COM[-1]:.1f}", f"{RAR:.1f}") == ("5.5", "3.9", "4.8")
    lead = {d: {k: np.array(v["per_chip_delta_raw_all7"]) for k, v in x.items()} for d, x in N["swap"].items()}
    yield "swap +0.8 +0.9 -0.1 -0.2 -1.1", [f"{N['swap']['60'][k]['delta_raw_all7']:+.1f}" for k in "ABCDE"] == [
        "+0.8", "+0.9", "-0.1", "-0.2", "-1.1"]
    yield "all 12 chips, after one and five minutes", all(
        len(x["B"]) == 12 and (x["B"] > x["D"]).all() and (x["A"] > x["C"]).all() and (x["E"] < 0).all()
        for x in (lead["60"], lead["300"]))
    yield "70, 63, 18, learning off 45", pct(N["which"], "ee_only", "full", "ei_only", "frozen") == [70, 63, 18, 45]
    s = N["surprise"]
    yield "replies 2.4, 2.9, 2.8", [f"{s['means'][k]:.1f}" for k in ("b_std_pl", "b_dev_pl", "b_ms_pl")] == ["2.4", "2.9", "2.8"]
    yield "surprise effect within 0.25 spikes", (s["dd_interaction_tost"]["bound"], s["dd_interaction_tost"]["equivalent"]) == (0.25, True)
    c = N["choice"]
    yield "choice 56, 51, 58", pct({k: v["rev_late_acc"] for k, v in c.items()}, "coached", "yoked_frozen", "yoked_replay") == [56, 51, 58]
    yield "first switch 55 against 55", pct({k: v["b1_late_acc"] for k, v in c.items()}, "coached", "yoked_frozen") == [55, 55]
    yield "12 new chips in each experiment", (
        len(v3("exp4_deviance/exp4_deviance")["result"]["valid_seeds"]) == len(c["coached"]["per_chip_rev_late_acc"]) == 12)
    yield "robot stood 60 and 52, 12 chips", (
        pct(N["s2"], "coached", "frozen") == [60, 52] and J("app1_confirm_v2/app1_confirm.json")["result"]["n_chips_used"] == 12)
    spent = [(p.parent, J(p.relative_to(ROOT / "outputs"))) for p in (ROOT / "outputs/v3_suite").rglob("budget.json") if "smoke" not in p.parts]
    ran = {f.stem for d, _ in spent for f in (d / "jobs").glob("*.json")}
    yield "five experiments in under four days of graphics-card time", (
        len(spent) == 6 and ran <= {x for _, b in spent for x in b["counted"]} and 3 < sum(b["gpu_s"] for _, b in spent) / 86400 < 4)
    sys.path.insert(0, str(ROOT / "scripts"))
    import ledger

    steps = [e.id for e in next(v for v in vars(ledger).values() if isinstance(v, (list, tuple)) and v and isinstance(v[0], ledger.Exp))]
    yield "over 100 recorded experiments before the twin was final", steps.index("V-tier1-b2") > 100
    yield "15 of 15 first tries fell, 2.4 s on average", (len(N["first"]), f"{np.mean(N['first']):.1f}") == (15, "2.4")
    yield "smarter decoder: 17 of 20 with the model, 15 of 20 without", N["dec"] == [17, 15]
    yield "the replayed first controller also falls within seconds", 1 < RUNS["early"]["surv"] < 3
    arms = N["direct"]["result"]["table"]
    yield "direct balancing 0 of 40, learning on and off", all(
        (arms[k]["full"], arms[k]["n"]) == (0, 40) for k in ("live_50hz_plastic_edit", "live_50hz_edit"))
    falls = [RUNS[("s2", "coached", 11, i)] for i in range(5)]
    yield "trials 2 to 4 fall, trial 5 stands", [r["surv"] >= 20 for r in falls] == [True, False, False, False, True]


def main():
    wrong = [name for name, ok in on_screen() if not ok]
    assert not wrong, f"the film says something the results do not: {wrong}"
    print(f"numbers: all {len(list(on_screen()))} agree with the result files")
    pace = [(len(x.split()) / d, len(x) / d, x) for sc in SC for x, d in zip(sc["subs"], layout(sc["name"])["dur"])]
    fastest = max(pace)
    assert fastest[0] < 3.4 and max(p[1] for p in pace) < 17, f"subtitle too fast to read: {fastest}"
    print(f"subtitles: at most {fastest[0]:.1f} words a second")


if __name__ == "__main__":
    main()
