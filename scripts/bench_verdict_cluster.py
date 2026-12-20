r"""Вердикты утверждений У16–У24 (PROTOCOL.md, раздел 9) по таблицам bench_station_ci.py.

Код написан и зафиксирован ДО вскрытия тестовых лет. Он читает только готовые
таблицы интервалов и ничего не пересчитывает: правила вердиктов — те, что
записаны в протоколе, и меняться после вскрытия не должны (раздел 6 протокола).

Нужные таблицы на каждый набор <s> (val, test, test_hard):
    python -u scripts/bench_station_ci.py --split <s>
    python -u scripts/bench_station_ci.py --split <s> --stations ARS --per-length
    python -u scripts/bench_station_ci.py --split <s> --stations ARS --per-length --subset act
    python -u scripts/bench_seeds.py                      # seeds_summary.csv (для У24)

Запуск:
    python -u scripts/bench_verdict_cluster.py                      # валидация
    python -u scripts/bench_verdict_cluster.py --splits test test_hard

Исход утверждения на одном наборе: «подтверждено», «опровергнуто» или «не
доказано» (У22 — единственное с третьим исходом по существу). Итог по двум
тестовым годам — по правилу раздела 5: подтверждено в обоих — подтверждено;
опровергнуто в обоих — опровергнуто; подтверждено в одном и опровергнуто в
другом — «зависит от обстановки»; «не доказано» хотя бы в одном — «не доказано».
Если отсутствуют обязательные строки или запуски, итог откладывается до получения данных.
"""
import os
import re
import csv
import argparse
import math

import bench_common as C

STATIONS = ["WNG", "CMO", "KAK", "HUA", "HER"]
NETS = ["unet", "saits", "timesnet", "imputeformer", "moment"]
INPUTS = ["F", "XYZ"]
SHORT, LONG, ALL = "≤120 мин", ">1000 мин", "все длины"
OK, BAD, UNPROVEN = "подтверждено", "опровергнуто", "не доказано"
INCOMPLETE = "недостаточно данных"


def load(path):
    """{(подмножество, станция, вход, a, b, группа): строка}; None, если файла нет."""
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8", newline="") as f:
        return {(r["subset"], r["station"], r["input"], r["a"], r["b"], r["group"]): r
                for r in csv.DictReader(f) if complete_interval(r)}


def complete_interval(r):
    for side in ("a", "b"):
        expected = 1 if r[side] in ("seadec", "pchip") else len(C.SEEDS)
        if r["seeds_" + side] != str(expected):
            return False
    if r["verdict"] not in ("a лучше", "b лучше", "не различимы"):
        return False
    return all(r[k] and math.isfinite(float(r[k])) for k in ("ci95_lo", "ci95_hi"))


def table_path(split, stations=None, subset="all"):
    return os.path.join(C.OUT, "station_ci_" + C.setname("", split)[1:]
                        + (f"_{stations}" if stations else "") + (f"_{subset}" if subset != "all" else "")
                        + ".csv")


def row(t, subset, st, inp, a, b, group):
    return t.get((subset, st, inp, a, b, group))


def check(items, want):
    """Сначала проверяет полноту сравнения, затем применяет критерий к каждой строке."""
    missing = [label for label, value in items if value is None]
    if missing:
        return INCOMPLETE, missing, len(items)
    bad = [label for label, value in items if not want(label, value)]
    return (OK if not bad else BAD), bad, len(items)


def U16(ars):
    items = []
    for inp in INPUTS:
        for n in NETS:
            for L, side in [(5, "b"), (15, "b"), (60, "b"), (1440, "a"), (2160, "a"),
                            (2880, "a"), (4320, "a")]:
                items.append(((n, inp, L, side),
                              row(ars, "all", "ARS", inp, f"{n}_local", "seadec", str(L))))
    return check(items, lambda label, r: r["verdict"] == f"{label[3]} лучше")


def U17(st):
    return check([((n, c, i), row(st, "all", c, i, f"{n}_local", "seadec", LONG))
                  for n in NETS for c in STATIONS for i in INPUTS],
                 lambda _, r: r["verdict"] == "a лучше")


def U18(st):
    return check([((n, c, i), row(st, "all", c, i, f"{n}_local", "seadec", SHORT))
                  for n in NETS for c in STATIONS for i in INPUTS],
                 lambda _, r: r["verdict"] == "b лучше")


def U19(st):
    items = []
    for i in INPUTS:
        for c in STATIONS:
            if c in ("WNG", "HER"):
                continue                      # ±3 %: утверждением не является
            items.append(((c, i), row(st, "all", c, i, "unet_local", "seadec", ALL)))
    return check(items, lambda label, r: (r["verdict"] == "a лучше") == (label[0] == "CMO"))


def U20(st):
    return check([(c, row(st, "all", c, "F", "seadec", "pchip", LONG)) for c in STATIONS],
                 lambda c, r: float(r["ci95_hi"]) < 15 if c == "CMO" else float(r["ci95_lo"]) > 25)


def U21(st):
    return check([(c, row(st, "all", c, "F", "moment_local", "moment_transfer", ALL))
                  for c in STATIONS], lambda _, r: r["verdict"] == "a лучше")


def U22(st):
    out, missing = [], []
    for c in STATIONS:
        r = row(st, "all", c, "F", "moment_local", "unet_local", ALL)
        if r is None:
            missing.append(c)
            continue
        lo, hi = float(r["ci95_lo"]), float(r["ci95_hi"])
        out.append(OK if (lo > -5 and hi < 5) else BAD if (lo > 5 or hi < -5) else UNPROVEN)
    if missing:
        return INCOMPLETE, missing, len(STATIONS)
    if BAD in out:
        return BAD, [c for c, o in zip(STATIONS, out) if o == BAD], len(out)
    if UNPROVEN in out:
        return UNPROVEN, [c for c, o in zip(STATIONS, out) if o == UNPROVEN], len(out)
    return OK, [], len(out)


def U23(ars_act):
    return check([((n, L), row(ars_act, "act", "ARS", "F", f"{n}_local", "seadec", str(L)))
                  for n in NETS for L in (1440, 4320)], lambda _, r: r["verdict"] == "a лучше")


def U24(split, summary_path=None):
    p = summary_path or os.path.join(C.OUT, "seeds_summary.csv")
    if not os.path.exists(p):
        return None
    pat = re.compile(r"^unet(?:_(?P<code>[A-Z]{3}))?_best(?P<x>_xyz)?$")
    items = {}
    with open(p, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            g = pat.match(r["model"])
            if not g or r["metric"] != "MAE" or r["gap"] != ALL or not r["set"].endswith("_" + split):
                continue
            code = g["code"] or C.CODE
            if r["set"] != C.setname(code, split):
                continue                      # только своя станция, не перенос
            key = (code, "XYZ" if g["x"] else "F")
            if r["n_seeds"] != str(len(C.SEEDS)) or set((r["seeds"] or "").split()) != set(map(str, C.SEEDS)):
                continue
            if not r["std"] or not r["mean"]:
                continue
            mean, sd = float(r["mean"]), float(r["std"])
            if math.isfinite(mean) and mean > 0 and math.isfinite(sd) and sd >= 0:
                items[key] = 100 * sd / mean
    want = [(c, i) for c in [C.CODE] + STATIONS for i in INPUTS]
    return check([(k, items.get(k)) for k in want], lambda _, relative_sd: relative_sd <= 1.5)


def combine(outs):
    """Итог по нескольким наборам (раздел 5 протокола)."""
    if not outs or all(o is None for o in outs):
        return "нет данных"
    if None in outs or INCOMPLETE in outs:
        return INCOMPLETE
    if UNPROVEN in outs:
        return UNPROVEN
    if all(o == OK for o in outs):
        return OK
    if all(o == BAD for o in outs):
        return BAD
    return "зависит от обстановки"


CLAIMS = [
    ("У16", "ARS: seadec точнее сетей на 5–60 мин, сети точнее seadec от 1440 мин"),
    ("У17", "станции: сети на месте точнее seadec на длинных дырах, оба входа"),
    ("У18", "станции: seadec точнее сетей на коротких дырах, оба входа"),
    ("У19", "станции: по сводной MAE U-Net лучше seadec на CMO, не лучше на KAK и HUA"),
    ("У20", "станции: seadec над PCHIP на длинных дырах — мало на CMO (≤15 %), много на остальных (≥25 %)"),
    ("У21", "станции: MOMENT на месте точнее своего переноса с Арти (вход F)"),
    ("У22", "станции: MOMENT на месте и U-Net на месте различаются не более чем на 5 % (вход F)"),
    ("У23", "ARS: в возмущённой половине окон сети точнее seadec на 1440 и 4320 мин"),
    ("У24", "разброс по сидам U-Net не больше 1.5 % среднего на каждой станции и входе"),
]


def verdicts(split, summary_path=None):
    st = load(table_path(split))
    ars = load(table_path(split, "ARS"))
    act = load(table_path(split, "ARS", "act"))
    res = {}
    for code, fn, t in [("У16", U16, ars), ("У17", U17, st), ("У18", U18, st), ("У19", U19, st),
                        ("У20", U20, st), ("У21", U21, st), ("У22", U22, st), ("У23", U23, act)]:
        res[code] = fn(t) if t is not None else None
    res["У24"] = U24(split, summary_path)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--splits", nargs="+", choices=["val", "test", "test_hard"], default=["val"])
    a = ap.parse_args()
    if len(set(a.splits)) != len(a.splits):
        ap.error("повтор одного и того же набора в --splits")
    per = {s: verdicts(s) for s in a.splits}
    for code, text in CLAIMS:
        print(f"\n{code}. {text}")
        outs = []
        for s in a.splits:
            r = per[s][code]
            if r is None:
                print(f"   {s}: нет таблицы")
                outs.append(None)
                continue
            outcome, bad, n = r
            outs.append(outcome)
            label = "не хватает" if outcome == INCOMPLETE else "нарушений"
            extra = f" — {label} {len(bad)} из {n}: {bad[:6]}" if bad else f" ({n} проверок)"
            print(f"   {s}: {outcome}{extra}")
        if len(a.splits) > 1:
            print(f"   ИТОГ: {combine(outs)}")


if __name__ == "__main__":
    main()
