"""Regenerate README figures from checked-in evaluation and trajectory artefacts."""

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results" / "final200-summary.json"
TRAJ = ROOT / "docs" / "trajectories"
IMAGES = ROOT / "docs" / "images"
IMAGES.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Modern AI research palette (high contrast on white card; dark/light GitHub safe)
PALETTE = {
    "0.6B SFT": "#94a3b8",
    "0.6B GRPO": "#3b82f6",
    "1.7B SFT": "#f59e0b",
    "1.7B GRPO": "#4f46e5",
    "gold": "#0d9488",
    "wrong_variant": "#f59e0b",
    "wrong_purchase": "#e11d48",
    "other": "#cbd5e1",
    "ink": "#0f172a",
    "muted": "#475569",
    "subtle": "#64748b",
    "grid": "#e2e8f0",
    "card_bg": "#f8fafc",
}

summary = json.loads(RESULTS.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- figure 1
def figure_results():
    configs = summary["configs"]
    names = [c["name"] for c in configs]
    rates = [c["strict_rate"] * 100 for c in configs]
    lo = [c["wilson95"][0] * 100 for c in configs]
    hi = [c["wilson95"][1] * 100 for c in configs]
    colors = [PALETTE.get(c["name"], c["color"]) for c in configs]
    counts = [c["strict_successes"] for c in configs]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(17.6, 5.6),
        facecolor="#ffffff",
        gridspec_kw={"width_ratios": [1.08, 1.16, 0.92]},
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.83, bottom=0.20, wspace=0.30)

    # Panel (a): Strict success rate with 95% Wilson CI
    ax = axes[0]
    ax.set_facecolor("#ffffff")
    x = list(range(4))
    ax.bar(x, rates, color=colors, width=0.62, edgecolor="#ffffff", linewidth=1.2, zorder=2)
    ax.errorbar(
        x,
        rates,
        yerr=[[r - l for r, l in zip(rates, lo)], [h - r for r, h in zip(rates, hi)]],
        fmt="none",
        ecolor="#1e293b",
        elinewidth=1.25,
        capsize=4.5,
        capthick=1.15,
        zorder=3,
    )
    for i, (r, h, k) in enumerate(zip(rates, hi, counts)):
        ax.text(
            i,
            h + 1.5,
            f"{k}/200",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=PALETTE["ink"],
        )
        ax.text(
            i,
            r / 2,
            f"{r:.1f}%",
            ha="center",
            va="center",
            fontsize=10.2,
            color="#ffffff",
            fontweight="bold",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["0.6B\nSFT", "0.6B\nGRPO", "1.7B\nSFT", "1.7B\nGRPO"], fontsize=9.8, color=PALETTE["ink"])
    ax.set_ylim(0, 74)
    ax.set_ylabel("Strict success rate (%)", fontsize=10, color=PALETTE["ink"])
    ax.set_title("(a) Strict success on Final-200 (n = 200)", fontsize=11.2, fontweight="bold", color=PALETTE["ink"], pad=10)
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=PALETTE["muted"])
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#cbd5e1")

    def bracket(axis, x1, x2, y, label):
        axis.plot([x1, x1, x2, x2], [y - 1.4, y, y, y - 1.4], color="#64748b", lw=1.05)
        axis.text((x1 + x2) / 2, y + 1.0, label, ha="center", va="bottom", fontsize=8.6, color="#334155")

    bracket(ax, 0, 1, 56.5, "McNemar p = 0.0755")
    bracket(ax, 2, 3, 65.5, "McNemar p = 0.0033")

    # Panel (b): Terminal outcome composition
    ax = axes[1]
    ax.set_facecolor("#ffffff")
    order = [
        ("gold_purchase", "Gold purchase", PALETTE["gold"]),
        ("partial_alternative_purchase", "Wrong variant (partial)", PALETTE["wrong_variant"]),
        ("wrong_purchase", "Wrong purchase", PALETTE["wrong_purchase"]),
    ]
    y = list(range(3, -1, -1))
    left = [0, 0, 0, 0]
    for key, label, color in order:
        vals = [c["reasons"].get(key, 0) for c in configs]
        ax.barh(y, vals, left=left, height=0.56, color=color, label=label, edgecolor="#ffffff", linewidth=0.9)
        for i, v in enumerate(vals):
            if v >= 9:
                ax.text(
                    left[i] + v / 2,
                    y[i],
                    str(v),
                    ha="center",
                    va="center",
                    fontsize=8.6,
                    color="#ffffff",
                    fontweight="bold",
                )
        left = [a + b for a, b in zip(left, vals)]
    others = [200 - v for v in left]
    ax.barh(y, others, left=left, height=0.56, color=PALETTE["other"], label="Other", edgecolor="#ffffff", linewidth=0.9)
    for i, v in enumerate(others):
        if v >= 5:
            ax.text(left[i] + v / 2, y[i], str(v), ha="center", va="center", fontsize=8.0, color="#334155")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.6, color=PALETTE["ink"])
    ax.set_xlim(0, 200)
    ax.set_xlabel("Number of tasks", fontsize=10, color=PALETTE["ink"])
    ax.set_title("(b) Terminal outcome composition", fontsize=11.2, fontweight="bold", color=PALETTE["ink"], pad=10)
    ax.grid(axis="x", color=PALETTE["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=PALETTE["muted"])
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#cbd5e1")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=4,
        frameon=False,
        fontsize=8.4,
        handlelength=1.1,
        columnspacing=1.0,
    )

    # Panel (c): GRPO conversion of SFT failure categories
    ax = axes[2]
    ax.set_facecolor("#ffffff")
    groups = ["Wrong\npurchase", "Wrong variant\n(near-miss)"]
    r06 = [
        summary["rescue"]["0.6B"]["wrong_purchase"],
        summary["rescue"]["0.6B"]["partial_alternative"],
    ]
    r17 = [
        summary["rescue"]["1.7B"]["wrong_purchase"],
        summary["rescue"]["1.7B"]["partial_alternative"],
    ]
    xs = [0, 1]
    w = 0.34
    b1 = ax.bar([i - w / 2 for i in xs], [100 * r["rate"] for r in r06], w, color=PALETTE["0.6B GRPO"], label="Qwen3-0.6B", edgecolor="#ffffff")
    b2 = ax.bar([i + w / 2 for i in xs], [100 * r["rate"] for r in r17], w, color=PALETTE["1.7B GRPO"], label="Qwen3-1.7B", edgecolor="#ffffff")
    for bars, rs in ((b1, r06), (b2, r17)):
        for bar, r in zip(bars, rs):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.8,
                f"{100 * r['rate']:.1f}%\n({r['rescued']}/{r['failed']})",
                ha="center",
                va="bottom",
                fontsize=8.2,
                color=PALETTE["ink"],
            )
    ax.set_xticks(xs)
    ax.set_xticklabels(groups, fontsize=9.6, color=PALETTE["ink"])
    ax.set_ylim(0, 34)
    ax.set_ylabel("Converted to gold purchase (%)", fontsize=10, color=PALETTE["ink"])
    ax.set_title("(c) SFT failures converted by GRPO", fontsize=11.2, fontweight="bold", color=PALETTE["ink"], pad=10)
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=PALETTE["muted"])
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#cbd5e1")
    ax.legend(frameon=False, fontsize=8.8, loc="upper left")

    fig.suptitle(
        "Qwen3 Small-Model Post-Training on Final-200 Clean (LoRA SFT vs. Online Multi-Turn GRPO)",
        fontsize=13.8,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.955,
    )
    fig.text(
        0.5,
        0.015,
        "Greedy decoding (seed 42)  |  8,192 context  |  1,024 observation budget  |  max 36 turns  |  Error bars: 95% Wilson CI",
        ha="center",
        fontsize=8.6,
        color=PALETTE["subtle"],
    )
    fig.savefig(IMAGES / "final200-results.png", dpi=200, facecolor="#ffffff")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def wrap(text, max_units):
    lines = []
    for chunk in str(text).split("\n"):
        line, used = "", 0
        for ch in chunk:
            w = 2 if ord(ch) > 0x2E7F else 1
            if used + w > max_units and line:
                lines.append(line)
                line, used = "", 0
            line += ch
            used += w
        if line:
            lines.append(line)
    return lines or [""]


def parse_obs(text):
    out = {}
    for line in (text or "").splitlines():
        if ": " in line:
            key, value = line.split(": ", 1)
            out[key.strip()] = value.strip()
    return out


def call_text(action):
    name, args = action["name"], action["arguments"]
    if not args:
        return f"{name}()"
    if name == "search_products":
        return f'search_products("{args.get("query", "")}")'
    if name == "open_product":
        return f'open_product("{args.get("asin", "")}")'
    if name == "select_option":
        return f'select_option("{args.get("value", "")}")'
    return f"{name}({json.dumps(args, ensure_ascii=False)})"


def search_summary(obs):
    match = re.search(r"Total results:\s*(\d+)", obs or "")
    total = match.group(1) if match else "?"
    prices = []
    for line in (obs or "").splitlines():
        parts = line.split("|")
        if len(parts) >= 4 and parts[0].strip().isdigit():
            token = parts[2].strip()
            try:
                prices += [float(x) for x in token.split(" to ")]
            except ValueError:
                pass
    if prices:
        return f"{total} results · page-1 prices ¥{min(prices):.0f}–¥{max(prices):.0f}"
    return f"{total} results"


def fmt_price(price):
    if " to " in price:
        low, high = price.split(" to ", 1)
        return f"¥{float(low):g}–¥{float(high):g}"
    try:
        return f"¥{float(price):g}"
    except ValueError:
        return f"¥{price}"


def fmt_options(raw):
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return raw
    if not isinstance(data, dict):
        return raw
    values = []
    for group in data.values():
        if isinstance(group, list):
            values.extend(group)
        else:
            values.append(group)
    if not values:
        return "(none)"
    return " / ".join(str(v) for v in values[:5])


def obs_summary(step):
    if step.get("done"):
        t = step.get("terminal") or {}
        reason = t.get("reward_type", "done")
        score = t.get("dimension_scores", {})
        prefix = "PASS " if reason == "gold_purchase" else "FAIL "
        return (
            f"{prefix}{reason} · reward {t.get('terminal_utility', 0):+.2f}"
            f" · key_options {score.get('key_options', 0):.1f}"
        )
    obs = step.get("observation") or ""
    d = parse_obs(obs)
    page = d.get("page_type", "")
    if page == "search_results":
        return search_summary(obs)
    if page == "product_detail":
        title = d.get("title", "")
        price = fmt_price(d.get("price", ""))
        selected = d.get("selected_options", "{}")
        if selected and selected != "{}":
            return f"product_detail · selected: {fmt_options(selected)} · {price}"
        avail = d.get("available_options", "{}")
        return f"{title} · {price} · options: {fmt_options(avail)}"
    if page == "information_subpage":
        content = d.get("content", "")
        if content in ("['']", "[]", ""):
            content = "(empty)"
        return f"{d.get('subpage', 'subpage')}: {content}"[:165]
    if page:
        return f"{page} · {obs[:120]}"
    return obs[:150]


def figure_trajectory():
    base = json.loads((TRAJ / "task-2449-base.json").read_text(encoding="utf-8"))
    sft = json.loads((TRAJ / "task-2449-sft.json").read_text(encoding="utf-8"))
    grpo = json.loads((TRAJ / "task-2449-grpo.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(18, 12.6), facecolor="#ffffff")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 12.6)
    ax.axis("off")

    ax.text(0.55, 12.34, "Qualitative Trajectory Comparison (Final-200 Task #2449)", fontsize=20, fontweight="bold", color=PALETTE["ink"], va="top")
    ax.text(
        0.57,
        11.86,
        "Identical user instruction, embedded ShopSimulator v2.1 environment, and greedy decoding (seed 42) across three Qwen3-1.7B checkpoints.",
        fontsize=10.3,
        color=PALETTE["subtle"],
        va="top",
    )

    # Instruction card
    ax.add_patch(
        FancyBboxPatch(
            (0.55, 10.52),
            16.9,
            1.04,
            boxstyle="round,pad=0.0,rounding_size=0.10",
            facecolor="#eef2ff",
            edgecolor="#c7d2fe",
            lw=1.0,
        )
    )
    ax.text(0.78, 11.34, "USER INSTRUCTION  ·  Task #2449", fontsize=8.8, color="#3730a3", fontweight="bold", va="top")
    ax.text(
        0.78,
        11.05,
        "请帮我推荐一款小份装的炼乳，每包 10–15 g，十五包左右，价格不超过 10 元，可以在家做面包馒头，还能当甜甜的酱涂抹上去。",
        fontsize=10.1,
        color=PALETTE["ink"],
        va="top",
    )
    ax.text(
        0.78,
        10.70,
        "Find a small-pack condensed milk: 10–15 g per pack, ~15 packs, price <= ¥10, suitable for baking and as a sweet spread.",
        fontsize=8.6,
        color=PALETTE["muted"],
        va="top",
    )

    columns = [
        {
            "x": 0.55,
            "num": "1",
            "title": "Base Qwen3-1.7B",
            "sub": "No post-training",
            "accent": "#64748b",
            "data": base,
            "banner": ("FAIL  invalid_tool_call  ·  reward -0.65", "#475569"),
            "note": "Emits semantically relevant search JSON, but omits the required <tool_call> wrapper and terminates on turn 1.",
        },
        {
            "x": 6.45,
            "num": "2",
            "title": "+ LoRA SFT",
            "sub": "Protocol valid, wrong SKU (8 turns)",
            "accent": "#e11d48",
            "data": sft,
            "banner": ("FAIL  wrong_purchase  ·  reward -0.85", "#e11d48"),
            "note": "Follows the multi-turn tool schema, but purchases a 350 g jar (¥15) instead of 10–15 g × 15 packs (<= ¥10).",
        },
        {
            "x": 12.35,
            "num": "3",
            "title": "+ Online GRPO",
            "sub": "Constraint-aware search & purchase (6 turns)",
            "accent": "#0d9488",
            "data": grpo,
            "banner": ("PASS  gold_purchase  ·  reward +1.00", "#0d9488"),
            "note": "Encodes pack-size constraints in the query, selects the 13 g × 15 SKU (¥8), verifies description, and buys.",
        },
    ]

    block_w = 5.45
    for col in columns:
        x = col["x"]
        ax.add_patch(
            FancyBboxPatch(
                (x, 10.00),
                0.42,
                0.42,
                boxstyle="round,pad=0.0,rounding_size=0.09",
                facecolor=col["accent"],
                edgecolor="none",
            )
        )
        ax.text(x + 0.21, 10.21, col["num"], ha="center", va="center", fontsize=11.8, fontweight="bold", color="#ffffff")
        ax.text(x + 0.55, 10.28, col["title"], fontsize=12.8, fontweight="bold", color=PALETTE["ink"], va="center")
        ax.text(x + 0.56, 9.94, col["sub"], fontsize=8.8, color=PALETTE["subtle"], va="center")
        ax.plot([x, x + block_w], [9.76, 9.76], color=PALETTE["grid"], lw=1.0)

        y = 9.55
        for step in col["data"]["steps"]:
            if step.get("action"):
                action = f'{step["n"]}  ->  ' + call_text(step["action"])
                obs_lines = wrap("<- " + obs_summary(step), 74)
            else:
                action = f'{step["n"]}  ->  raw model output:'
                obs_lines = wrap(step.get("raw", ""), 72)
                obs_lines += wrap("FAIL invalid_tool_call — " + step.get("parse_error", ""), 74)
            action_lines = wrap(action, 62)
            h = 0.12 + len(action_lines) * 0.195 + len(obs_lines) * 0.178
            ax.add_patch(
                FancyBboxPatch(
                    (x, y - h),
                    block_w,
                    h,
                    boxstyle="round,pad=0.0,rounding_size=0.055",
                    facecolor=PALETTE["card_bg"],
                    edgecolor=PALETTE["grid"],
                    lw=0.75,
                )
            )
            ax.add_patch(Rectangle((x, y - h), 0.055, h, facecolor=col["accent"], edgecolor="none"))
            ty = y - 0.10
            for line in action_lines:
                ax.text(x + 0.17, ty, line, fontsize=8.8, fontweight="bold", color=PALETTE["ink"], va="top")
                ty -= 0.195
            for line in obs_lines:
                ax.text(x + 0.17, ty, line, fontsize=8.0, color=PALETTE["muted"], va="top")
                ty -= 0.178
            y -= h + 0.115

        if col["num"] == "1":
            note_lines = wrap(col["note"], 70)
            h = 0.22 + len(note_lines) * 0.185
            ax.add_patch(
                FancyBboxPatch(
                    (x, y - h),
                    block_w,
                    h,
                    boxstyle="round,pad=0.0,rounding_size=0.06",
                    facecolor="#f1f5f9",
                    edgecolor="#cbd5e1",
                    linestyle="--",
                    lw=0.85,
                )
            )
            ty = y - 0.12
            for line in note_lines:
                ax.text(x + 0.17, ty, line, fontsize=8.4, color="#334155", style="italic", va="top")
                ty -= 0.185

        text, color = col["banner"]
        ax.add_patch(
            FancyBboxPatch(
                (x, 1.12),
                block_w,
                0.42,
                boxstyle="round,pad=0.0,rounding_size=0.07",
                facecolor=color,
                edgecolor="none",
            )
        )
        ax.text(x + block_w / 2, 1.33, text, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#ffffff")

    # Takeaway strip
    ax.add_patch(
        FancyBboxPatch(
            (0.55, 1.86),
            16.9,
            0.90,
            boxstyle="round,pad=0.0,rounding_size=0.08",
            facecolor="#f8fafc",
            edgecolor="#cbd5e1",
            lw=1.0,
        )
    )
    ax.text(0.78, 2.62, "CASE-STUDY SUMMARY (SINGLE ILLUSTRATIVE EPISODE)", fontsize=8.4, color="#4f46e5", fontweight="bold", va="top")
    ax.text(
        0.78,
        2.36,
        "SFT establishes valid multi-turn tool formatting; online GRPO refines query formulation and SKU selection.",
        fontsize=10.4,
        color=PALETTE["ink"],
        fontweight="bold",
        va="top",
    )
    ax.text(
        0.78,
        2.06,
        "This single-task trace illustrates behavioral differences across checkpoints and complements—rather than replaces—the paired 200-task statistics.",
        fontsize=8.5,
        color=PALETTE["muted"],
        va="top",
    )

    ax.text(
        0.55,
        0.52,
        "Final-200 Clean  |  greedy decoding (seed 42)  |  8,192 context  |  1,024 observation tokens  |  max 36 turns.  "
        "Observations are abbreviated for display; tool calls and rewards are verbatim.",
        fontsize=8.2,
        color=PALETTE["subtle"],
        va="top",
    )
    ax.text(
        0.55,
        0.26,
        "Full verbatim transcripts: docs/trajectories/task-2449-{base,sft,grpo}.json",
        fontsize=8.2,
        color="#94a3b8",
        va="top",
    )

    fig.savefig(IMAGES / "trajectory-2449.png", dpi=200, facecolor="#ffffff")
    plt.close(fig)


if __name__ == "__main__":
    figure_results()
    figure_trajectory()
    print("wrote", IMAGES / "final200-results.png")
    print("wrote", IMAGES / "trajectory-2449.png")
