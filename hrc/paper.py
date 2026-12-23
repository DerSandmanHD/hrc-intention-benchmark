"""Generate private aggregate tables, paired analyses and vector figures from saved predictions."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .benchmark import METRICS, paired
from .data import digest
from .final import PILOT, ROOT, read
from .model import VARIANTS

LABELS = (
    "MLP",
    "GRU",
    "Transformer",
    "Temporal-channel",
    "CLIP additive",
    "CLIP modality",
    "CLIP cross-attention",
)
NAMES = dict(zip((v + "_pose0" for v in VARIANTS), LABELS, strict=True))
UNIFORM = "uniform_visible_choice_expected_top1"
GAZE = "nearest_gaze_top1"
OBJ = "object_top1"
BASE = "clip_transformer_pose0"
MOD = "clip_modality_pose0"
ENDPOINTS = ("intention_macro_f1", "receiving_hand_macro_f1", OBJ, "joint_accuracy")
EXTRA = (
    UNIFORM,
    "object_top1_multiple_visible",
    "constant_right",
    "fetch_to_handover",
    "handover_to_fetch",
)
HYPOTHESES = (
    ("H1", BASE, ENDPOINTS[0], "transformer_pose0", ENDPOINTS[0]),
    ("H2", MOD, ENDPOINTS[3], BASE, ENDPOINTS[3]),
    ("H3", MOD, OBJ, MOD, GAZE),
    ("H4", MOD, OBJ, MOD, UNIFORM),
)


def save_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def holm(ps):
    result = [None] * len(ps)
    last = 0
    for rank, i in enumerate(sorted(range(len(ps)), key=lambda i: 1 if ps[i] is None else ps[i])):
        if ps[i] is not None:
            last = max(last, min(1.0, (len(ps) - rank) * ps[i]))
            result[i] = last
    return result


def value(row, key):
    if key == "constant_right":
        return row["hand_support"][1] / row["hand_windows"] if row["hand_windows"] else None
    if key in ("fetch_to_handover", "handover_to_fetch"):
        i, j = (1, 2) if key == "fetch_to_handover" else (2, 1)
        support = row["intention"]["support"][i]
        return row["intention_confusion"][i][j] / support if support else None
    return row[key]


def partition(row):
    """Object errors condition on true Fetch. Joint errors form a separate partition."""
    obj = row["object_counts"]
    phase_errors = row["windows"] - int(np.trace(row["intention_confusion"]))
    if row["joint_windows"] != row["windows"]:
        raise ValueError("This partition requires complete applicable arguments")
    result = dict(
        fetch=obj["annotated"],
        absent=obj["annotated"] - obj["visible"],
        wrong_visible=obj["visible"] - obj["correct"],
        correct_object=obj["correct"],
        total=row["windows"],
        wrong_phase=phase_errors,
        wrong_argument_given_phase=row["windows"] - row["joint_correct"] - phase_errors,
        joint_correct=row["joint_correct"],
    )
    if min(result.values()) < 0:
        raise ValueError("Inconsistent error counts")
    return result


def validate(report, lock=None):
    if (
        report["split"] not in ("validation", "test")
        or report["synthetic"]
        or report["smoke"]
        or not report["sensitivity"]
        or report["manifest_sha256"] != PILOT
        or report["config"] != read(ROOT / "configs/benchmark.json")
        or set(report["runs"]) != set(NAMES)
    ):
        raise ValueError("Expected the two-sided primary benchmark")
    if report["split"] == "test" and lock is None:
        raise ValueError("Missing test lock")
    if lock is not None:
        if (
            lock["manifest_sha256"] != report["manifest_sha256"]
            or lock["split"] != [165, 26, 23]
            or any(digest(ROOT / path) != sha for path, sha in lock["protocol"].items())
        ):
            raise ValueError("Protocol or manifest mismatch")
        locked = {
            (r["model"] + "_pose0", r["seed"]): r["sha256"]
            for r in lock["groups"]["benchmark"]["checkpoints"]
        }
    baseline = None
    for model, records in report["runs"].items():
        if [r["seed"] for r in records] != [42, 43, 44]:
            raise ValueError("Missing or unordered seeds")
        for record in records:
            if lock and record["sha256"] != locked[model, record["seed"]]:
                raise ValueError("Unregistered checkpoint")
            people = record["by_participant"]
            r = record["overall"]
            if len(people) != 3 or sum(p["windows"] for p in people) != r["windows"]:
                raise ValueError("Invalid participant support")
            if report["split"] == "test" and "events" not in record:
                raise ValueError("Missing event summaries")
            if "events" in record:
                events = record["events"]
                if (
                    sum(e["windows"] for e in events) != r["joint_windows"]
                    or sum(e["correct"] for e in events) != r["joint_correct"]
                    or len({e["record"] for e in events})
                    != (23 if report["split"] == "test" else 26)
                ):
                    raise ValueError("Incomplete recording summaries")
            for key in ("hand_confusion", "intention_confusion"):
                np.testing.assert_array_equal(np.sum([p[key] for p in people], axis=0), r[key])
            for key, v in r["object_counts"].items():
                if sum(p["object_counts"][key] for p in people) != v:
                    raise ValueError(f"Inconsistent participant totals: {key}")
            signature = [
                (
                    p["intention"]["support"],
                    p["hand_support"],
                    p["object_counts"]["annotated"],
                    p["object_counts"]["visible"],
                    p[GAZE],
                    p[UNIFORM],
                )
                for p in [r, *people]
            ]
            if baseline is not None and signature != baseline:
                raise ValueError("Mismatched support or baseline")
            baseline = signature


def by_wearer(records, metric):
    groups = zip(*(r["by_participant"] for r in records), strict=True)
    return [
        mean(vals) if None not in vals else None
        for group in groups
        for vals in [[value(row, metric) for row in group]]
    ]


def comparisons(runs):
    rows = []
    for tag, a, ma, b, mb in HYPOTHESES:
        diffs = [
            x - y
            for x, y in zip(by_wearer(runs[a], ma), by_wearer(runs[b], mb), strict=True)
            if x is not None and y is not None
        ]
        stats = paired(diffs)
        lo, hi = stats["ci95"] or (None, None)
        rows.append(
            dict(
                hypothesis=tag,
                model=a,
                metric=ma,
                control=b,
                reference_metric=mb,
                n=len(diffs),
                delta=stats["mean"],
                low=lo,
                high=hi,
                p=stats["p"],
            )
        )
    for row, p in zip(rows, holm([r["p"] for r in rows])):
        row["p_holm"] = p
    return rows


def tables(runs, folder):
    means, people, counts, confusion, events, classes = [], [], [], [], [], []
    for name in NAMES:
        records = runs[name]
        for metric in METRICS + EXTRA:
            vals = [value(r["overall"], metric) for r in records]
            per = by_wearer(records, metric)
            stats = paired([v for v in per if v is not None])
            low, high = stats["ci95"] or (None, None)
            means.append(
                dict(
                    model=name,
                    metric=metric,
                    mean=mean(vals) if None not in vals else None,
                    sd=stdev(vals) if None not in vals else None,
                    n_people=stats["n"],
                    equal_person=stats["mean"],
                    low=low,
                    high=high,
                )
            )
            for i, v in enumerate(per):
                p = records[0]["by_participant"][i]
                people.append(
                    dict(
                        model=name,
                        wearer=i + 1,
                        metric=metric,
                        seed_mean=v,
                        windows=p["windows"],
                        fetch=p["object_counts"]["annotated"],
                        left=p["hand_support"][0],
                        right=p["hand_support"][1],
                    )
                )
        for run in records:
            row = run["overall"]
            key = dict(model=name, seed=run["seed"])
            counts.append(dict(**key, **partition(row)))
            for task in ("intention", "hand"):
                for i, actual in enumerate(row[task + "_confusion"]):
                    classes.append(
                        dict(
                            **key,
                            task=task,
                            label=i,
                            support=sum(actual),
                            precision=row[task]["precision"][i],
                            recall=row[task]["recall"][i],
                        )
                    )
                    for j, n in enumerate(actual):
                        confusion.append(
                            dict(
                                **key,
                                task=task,
                                truth=i,
                                prediction=j,
                                count=n,
                                rate=n / sum(actual) if sum(actual) else None,
                            )
                        )
            for e in run.get("events", []):
                events.append(dict(**key, **e, accuracy=e["correct"] / e["windows"]))
    for title, items in (
        ("metrics", means),
        ("participants", people),
        ("errors", counts),
        ("confusion", confusion),
        ("classes", classes),
        ("contrasts", comparisons(runs)),
    ):
        save_csv(folder / (title + ".csv"), items)
    if events:
        save_csv(folder / "events.csv", events)
        summary = []
        for name in NAMES:
            for phase in range(3):
                subset = [e for e in events if e["model"] == name and e["phase"] == phase]
                if subset:
                    summary.append(
                        dict(
                            model=name,
                            phase=phase,
                            events=len(subset) // 3,
                            first=mean(e["first"] for e in subset),
                            within_event=mean(e["accuracy"] for e in subset),
                        )
                    )
        save_csv(folder / "event_summary.csv", summary)
    return {(r["model"], r["metric"]): r for r in means}


def latex(folder, stats, runs):
    lines = [
        r"\begingroup\small\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrrr}",
        r"Model & Intent F1 & Hand F1 & Object & Joint \\ \hline",
    ]
    for name, title in NAMES.items():
        cells = []
        for key in ENDPOINTS:
            r = stats[name, key]
            cells.append(rf"${r['mean']:.3f}\pm {r['sd']:.3f}$")
        lines.append(" & ".join([title, *cells]) + r" \\")
    lines.append(r"\hline")
    for key, label in (
        (GAZE, "Nearest gaze"),
        (UNIFORM, "Uniform expectation"),
        ("candidate_recall", "Candidate recall"),
    ):
        lines.append(rf"{label} & -- & -- & {stats[MOD,key]['mean']:.3f} & -- \\")
    lines.extend([r"\end{tabular}", r"\endgroup"])
    (folder / "models.tex").write_text("\n".join(lines))
    contrasts = [
        r"\begin{tabular}{lrrrr}",
        r"Contrast & $n$ & $\Delta$ & 95\% CI & $p_{\rm Holm}$ \\ \hline",
    ]
    for r in comparisons(runs):
        ci = "--" if r["low"] is None else f"[{r['low']:.3f}, {r['high']:.3f}]"
        p = "--" if r["p_holm"] is None else f"{r['p_holm']:.3f}"
        delta = "--" if r["delta"] is None else f"{r['delta']:.3f}"
        contrasts.append(rf"{r['hypothesis']} & {r['n']} & {delta} & {ci} & {p} \\")
    (folder / "contrasts.tex").write_text("\n".join(contrasts + [r"\end{tabular}"]))


def figures(runs, folder, split, stats):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update(
        {
            "font.size": 8,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "axes.titleweight": "bold",
            "text.color": "#182d45",
            "axes.labelcolor": "#182d45",
            "xtick.color": "#314862",
            "ytick.color": "#314862",
        }
    )

    def save(fig, name):
        for suffix in ("svg", "pdf", "png"):
            fig.savefig(folder / f"{name}.{suffix}", dpi=300, bbox_inches="tight", pad_inches=0.07)
        plt.close(fig)

    palette = ("#006f73", "#ab511a", "#7051a3")
    for task, labels, key in (
        ("intention", ["C", "F", "H"], "C   Continue\nF   Fetch\nH   Handover"),
        ("hand", ["L", "R"], "L   Left\nR   Right"),
    ):
        fig, axes = plt.subplots(2, 4, figsize=(7.1, 3.8))
        fig.subplots_adjust(hspace=0.56, wspace=0.31, top=0.85, bottom=0.1, left=0.075, right=0.99)
        for ax, (model, name) in zip(axes.flat, NAMES.items()):
            matrix = np.asarray([r["overall"][task + "_confusion"] for r in runs[model]], float)
            support = matrix.sum(2, keepdims=True)
            pct = np.divide(
                matrix, support, where=support > 0, out=np.full_like(matrix, np.nan)
            ).mean(0)
            ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
            ax.set_title(name, fontsize=8, pad=4)
            ax.set_xticks(range(len(labels)), labels)
            ax.set_yticks(range(len(labels)), labels)
            ax.tick_params(length=0, pad=3)
            for (i, j), v in np.ndenumerate(pct):
                ax.text(
                    j,
                    i,
                    "—" if np.isnan(v) else f"{100*v:.1f}",
                    ha="center",
                    va="center",
                    color="white" if v > 0.56 else "#123557",
                    fontsize=7.6,
                )
        axes.flat[-1].axis("off")
        axes.flat[-1].text(
            0.05,
            0.94,
            key + "\n\nRow percentages\nMean of three seeds",
            linespacing=1.35,
            va="top",
            transform=axes.flat[-1].transAxes,
        )
        fig.suptitle(
            f"{split.title()}  /  {'Intention' if task=='intention' else 'Receiving hand'}",
            fontsize=10,
            fontweight="bold",
        )
        fig.supylabel("True class", fontsize=8)
        fig.supxlabel("Predicted class", fontsize=8, y=0)
        save(fig, task + "_confusion")

    fig, axes = plt.subplots(1, 4, figsize=(7.1, 2.95), sharey=True)
    fig.subplots_adjust(top=0.74, bottom=0.2, left=0.23, right=0.98, wspace=0.28)
    for ax, metric, title in zip(
        axes, ENDPOINTS, ("Intent F1", "Hand F1", "Object top-1", "Joint accuracy")
    ):
        ax.set_title(title, fontsize=8.5)
        ax.set_xlim(-0.025, 1.025)
        ax.set_xticks([0, 0.5, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="x", color="#dce4e7", linewidth=0.65)
        ax.set_yticks(range(7), list(NAMES.values())[::-1])
        ax.tick_params(length=0, pad=3)
        for i, name in enumerate(reversed(NAMES)):
            s = stats[name, metric]
            if s["low"] is not None:
                ax.plot([s["low"], s["high"]], [i, i], lw=1.3, color="#7293a4", zorder=2)
            for person, v in enumerate(by_wearer(runs[name], metric)):
                if v is not None:
                    ax.scatter(
                        v,
                        i + 0.16 * (person - 1),
                        s=11,
                        marker=("o", "^", "s")[person],
                        facecolor=palette[person],
                        edgecolor="white",
                        lw=0.3,
                        zorder=3,
                        label=f"Wearer {person+1}" if not i else None,
                    )
            if s["equal_person"] is not None:
                ax.scatter(
                    s["equal_person"], i, marker="|", s=50, color="#102132", lw=1.25, zorder=4
                )
    fig.suptitle(
        f"{split.title()}  /  Performance by wearer", fontsize=10, fontweight="bold", y=0.98
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        frameon=False,
        ncol=3,
        fontsize=7,
    )
    fig.text(
        0.5,
        0.015,
        "Symbols show each wearer's seed mean. Vertical marks show the equal-wearer mean. Lines show 95% bootstrap intervals.",
        ha="center",
        fontsize=7,
    )
    save(fig, "wearers")

    fig, ax = plt.subplots(figsize=(7.1, 2.9))
    fig.subplots_adjust(top=0.8, left=0.24, right=0.89, bottom=0.22)
    for i, name in enumerate(reversed(NAMES)):
        c = runs[name][0]["overall"]["object_counts"]
        hit = stats[name, OBJ]["mean"]
        ceiling = stats[name, "candidate_recall"]["mean"]
        left = 0
        for frac, label, color in (
            (hit, "Correct", "#00696b"),
            (ceiling - hit, "Wrong selection", "#9ccfd0"),
            (1 - ceiling, "Target absent", "#f3bb79"),
        ):
            ax.barh(i, frac, left=left, color=color, height=0.68, label=label if not i else None)
            left += frac
        ax.text(1.015, i, f"{100*hit:.1f}%", va="center", fontsize=7.5)
    ax.set_yticks(range(7), list(NAMES.values())[::-1])
    ax.set_xlim(0, 1)
    ax.tick_params(length=0)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title(
        f"{split.title()}  /  Object selection across {c['annotated']:,} annotated Fetch windows",
        loc="left",
        pad=20,
        fontsize=9,
    )
    for ref, style, desc in ((GAZE, "--", "Gaze"), (UNIFORM, ":", "Uniform")):
        x = stats[MOD, ref]["mean"]
        ax.axvline(x, color="#182d45", linestyle=style, lw=1.1)
        ax.text(
            x,
            1.025,
            f"{desc} {x:.1%}",
            ha="center",
            transform=ax.get_xaxis_transform(),
            fontsize=7.5,
        )
    fig.legend(
        *ax.get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=8
    )
    save(fig, "object_errors")


def development(work, folder):
    """Reuse the original additive reference without fitting another control."""
    from .final import RECIPES, verify_group

    for group in RECIPES:
        verify_group(work, group)
    control = read(work / "validation-report" / "report.json")["runs"][BASE]
    rows = []
    for group in RECIPES[1:]:
        data = read(work / "ablations" / (group + "-validation") / "report.json")
        for model, runs in data["runs"].items():
            if [r["seed"] for r in runs] != [42, 43, 44]:
                raise ValueError("Unmatched ablation seeds")
            for metric in ENDPOINTS:
                scores = [r["overall"][metric] for r in runs]
                delta = [v - r["overall"][metric] for v, r in zip(scores, control, strict=True)]
                people = [
                    a - b
                    for a, b in zip(
                        by_wearer(runs, metric), by_wearer(control, metric), strict=True
                    )
                    if a is not None and b is not None
                ]
                rows.append(
                    dict(
                        group=group,
                        model=model,
                        reference=BASE,
                        metric=metric,
                        mean=mean(scores),
                        sd=stdev(scores),
                        delta=mean(delta),
                        delta_sd=stdev(delta),
                        delta42=delta[0],
                        delta43=delta[1],
                        delta44=delta[2],
                        wearer_delta=mean(people) if people else None,
                    )
                )
    save_csv(folder / "ablation_validation.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--approved-sha256")
    parser.add_argument(
        "--development", type=Path, help="Also check the private validation matrices"
    )
    args = parser.parse_args()
    report = read(args.report)
    if report["split"] == "test" and (not args.lock or digest(args.lock) != args.approved_sha256):
        parser.error("Supply the approved digest and matching lock for held-out results")
    validate(report, read(args.lock) if args.lock else None)
    args.output.mkdir(parents=True, exist_ok=False)
    runs = report["runs"]
    if args.development:
        development(args.development, args.output)
    stats = tables(runs, args.output)
    latex(args.output, stats, runs)
    figures(runs, args.output, report["split"], stats)
    (args.output / "provenance.json").write_text(
        json.dumps(
            dict(
                split=report["split"],
                report_sha256=digest(args.report),
                lock_sha256=digest(args.lock) if args.lock else None,
                seeds=report["config"]["seeds"],
                manifest_sha256=report["manifest_sha256"],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
