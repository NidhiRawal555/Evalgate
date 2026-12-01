
"""Writes a Markdown report: a scorecard suitable for a pull request comment."""

import math


def write_report(path, run, decision, reasons, cur=None, old=None):

    icon = {
        "PASS": "✅",
        "BLOCK": "❌",
        "NO BASELINE": "ℹ️"
    }[decision]

    L = [
        f"# EvalGate report: {run['version']}",
        "",
        f"**Decision: {icon} {decision}**",
        "",
        f"- Assistant: `{run['endpoint']}`",
        f"- Tests run: {len(run['results'])}",
        f"- Median answer time: {run['median_latency']:.1f} s",
        ""
    ]

    # Explain the gate decision
    if reasons:
        L += ["## Why", ""]
        L += [f"- {r}" for r in reasons]
        L.append("")

    # Compare against baseline
    if cur and old:
        L += [
            "## Scorecard (pass rate)",
            "",
            "| Category | Baseline | This version | Change |",
            "|---|---|---|---|"
        ]

        L.append(
            f"| **Overall** | {old['overall']:.0f}% | "
            f"{cur['overall']:.0f}% | "
            f"{cur['overall'] - old['overall']:+.0f} |"
        )

        for cat in sorted(cur["categories"]):
            o = old["categories"].get(cat)
            n = cur["categories"][cat]

            if o is not None:
                L.append(
                    f"| {cat} | {o:.0f}% | {n:.0f}% | {n-o:+.0f} |"
                )
            else:
                L.append(
                    f"| {cat} | - | {n:.0f}% | new |"
                )

        L.append("")

    # NEW: Ragas evaluation section
    ragas_results = [
        r for r in run["results"]
        if r.get("ragas_scores") is not None
    ]

    if ragas_results:
        L += [
            "## Ragas Evaluation",
            "",
            "| Test ID | Faithfulness |",
            "|---|---|"
        ]

        for r in ragas_results:
            faithfulness = r["ragas_scores"].get("faithfulness")

            if (
                isinstance(faithfulness, (int, float))
                and math.isfinite(faithfulness)
            ):
                score_text = f"{faithfulness:.2f}"
            else:
                score_text = "N/A"

            L.append(f"| {r['id']} | {score_text} |")

        L.append("")

    # Show failing tests
    fails = [
        r for r in run["results"]
        if not r["passed"]
    ]

    if fails:
        L += ["## Failing tests", ""]

        for r in fails:
            ans = r["answer"].replace("\n", " ")
            ans = ans[:300] + ("..." if len(ans) > 300 else "")

            L += [
                f"**{r['id']}** ({r['category']}): {r['question']}  ",
                f"Problem: {'; '.join(r['reasons'])}  ",
                f"Answer: _{ans}_",
                ""
            ]

    # Write Markdown report
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
