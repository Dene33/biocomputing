from draw import RUNS, J, N
from pace import layout
from scenes import COM, RAR, SC


def on_screen():
    real, early, tuned, new = N["feat"], N["early"], N["tune"], N["new"]
    study1, study2, pole = N["s1"], N["s2"], N["cp"]["part2_cartpole"]["by_mode"]
    falls = [RUNS[("s2", "coached", 11, i)] for i in range(5)]
    rate = lambda arm: round(study1[arm][0] * 100)  # noqa: E731
    yield "early model 6 of 13", early["inside"] == 6 and 19 - len(early["unread"]) == 13
    yield "twin 18 of 19 on the tuning chip", (tuned["inside"], tuned["of"]) == (18, 19)
    yield "twin 16 of 19 on new chips", (new["inside"], new["of"]) == (16, 19)
    yield "two new chips", len(J("stage2c_holdout_v2/stage2c_holdout.json")["hold_seeds"]) == 2
    yield "almost seven times too much", 6.5 < N["run_x"] < 7
    yield "weak pulse sets off all: 9 real", round(real["small_all8"]["median"] * 100) == 9
    yield "0 of 8 ran away, 6 passed", N["hour"] == (0, 6, 8)
    yield "caught 33, rule off 18", (rate("live_plastic"), rate("stdp_off")) == (33, 18)
    yield "standing 6.9 s against 5.4 s", [f"{study1[k][1]:.1f}" for k in ("live_plastic", "stdp_off")] == ["6.9", "5.4"]
    yield "stood 60, 52, 48, 4", [round(study2[k] * 100) for k in ("coached", "frozen", "random", "nofix")] == [60, 52, 48, 4]
    yield "12 new chips in both studies", all(J(f"app{k}_confirm_v2/app{k}_confirm.json")["result"]["n_chips_used"] == 12
                                              for k in (1, 2))
    yield "pole 16.7 s off, 16.0 s on", (f"{N['pole_off']:.1f}", f"{N['pole_on']:.1f}") == ("16.7", "16.0")
    yield "no learning mode beat learning off", all(m["mean_s"] <= pole["frozen"]["mean_s"] for m in pole.values())
    yield "trials 2 to 4 fall, trial 5 stands", [r["surv"] >= 20 for r in falls] == [True, False, False, False, True]
    yield "reply 21 to 16, rare tap 21", (round(COM[0]), round(COM[-1]), round(RAR)) == (21, 16, 21)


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
