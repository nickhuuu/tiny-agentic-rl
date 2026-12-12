"""Regenerate the two README figures from the checked-in result artefacts."""
import json
import math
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

summary = json.loads(RESULTS.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- figure 1
def figure_results():
    configs = summary["configs"]
    names = [c["name"] for c in configs]
    rates = [c["strict_rate"] * 100 for c in configs]
    lo = [c["wilson95"][0] * 100 for c in configs]
    hi = [c["wilson95"][1] * 100 for c in configs]
    colors = [c["color"] for c in configs]
    counts = [c["strict_successes"] for c in configs]

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.3),
                             gridspec_kw={"width_ratios": [1.05, 1.15, 0.9]})
    fig.subplots_adjust(left=0.055, right=0.985, top=0.86, bottom=0.19, wspace=0.32)

    ax = axes[0]
    x = range(4)
    ax.bar(x, rates, color=colors, width=0.66, edgecolor="white", linewidth=1.2, zorder=2)
    ax.errorbar(x, rates, yerr=[ [r - l for r, l in zip(rates, lo)],
                                 [h - r for r, h in zip(rates, hi)] ],
                fmt="none", ecolor="#374151", elinewidth=1.2, capsize=5, zorder=3)
    for i, (r, k) in enumerate(zip(rates, counts)):
        ax.text(i, r + 2.4, f"{k}/200", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold", color="#111827")
        ax.text(i, r / 2, f"{r:.1f}%", ha="center", va="center",
                fontsize=10.5, color="white", fontweight="bold")
    ax.set_xticks(list(x))
    ax.set_xticklabels(["0.6B\nSFT", "0.6B\nGRPO", "1.7B\nSFT", "1.7B\nGRPO"], fontsize=10)
    ax.set_ylim(0, 66)
    ax.set_ylabel("Strict success (%)", fontsize=10)
    ax.set_title("(a) Strict success on Final-200 (n = 200)", fontsize=11.5, pad=10)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)

    # paired significance brackets
    def bracket(ax, x1, x2, y, text, p):
        ax.plot([x1, x1, x2, x2], [y - 1.2, y, y, y - 1.2], color="#6b7280", lw=1)
        ax.text((x1 + x2) / 2, y + 1.0, text, ha="center", va="bottom",
                fontsize=8.5, color="#374151")

    bracket(ax, 0, 1, 52.5, "p = 0.076", None)
    bracket(ax, 2, 3, 61.0, "p = 0.0033 **", None)

    ax = axes[1]
    order = [("gold_purchase", "Gold purchase", "#2ca02c"),
             ("wrong_purchase", "Wrong purchase", "#d62728"),
             ("partial_alternative_purchase", "Wrong variant", "#ff7f0e")]
    y = list(range(3, -1, -1))
    left = [0, 0, 0, 0]
    for key, label, color in order:
        vals = [c["reasons"].get(key, 0) for c in configs]
        ax.barh(y, vals, left=left, height=0.58, color=color, label=label,
                edgecolor="white", linewidth=0.8)
        for i, v in enumerate(vals):
            if v >= 9:
                ax.text(left[i] + v / 2, y[i], str(v), ha="center", va="center",
                        fontsize=8.5, color="white", fontweight="bold")
        left = [a + b for a, b in zip(left, vals)]
    others = [200 - v for v in left]
    ax.barh(y, others, left=left, height=0.58, color="#9ca3af", label="Other",
            edgecolor="white", linewidth=0.8)
    for i, v in enumerate(others):
        if v >= 5:
            ax.text(left[i] + v / 2, y[i], str(v), ha="center", va="center",
                    fontsize=8, color="white")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlim(0, 200)
    ax.set_xlabel("Tasks", fontsize=10)
    ax.set_title("(b) Outcome composition", fontsize=11.5, pad=10)
    ax.grid(axis="x", color="#e5e7eb", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4,
              frameon=False, fontsize=8.5, handlelength=1.2, columnspacing=1.2)

    ax = axes[2]
    groups = ["Wrong\npurchase", "Wrong variant\n(near-miss)"]
    r06 = [summary["rescue"]["0.6B"]["wrong_purchase"],
           summary["rescue"]["0.6B"]["partial_alternative"]]
    r17 = [summary["rescue"]["1.7B"]["wrong_purchase"],
           summary["rescue"]["1.7B"]["partial_alternative"]]
    xs = [0, 1]
    w = 0.34
    b1 = ax.bar([i - w / 2 for i in xs], [100 * r["rate"] for r in r06], w,
                color="#3182bd", label="0.6B", edgecolor="white")
    b2 = ax.bar([i + w / 2 for i in xs], [100 * r["rate"] for r in r17], w,
                color="#e6550d", label="1.7B", edgecolor="white")
    for bars, rs in ((b1, r06), (b2, r17)):
        for bar, r in zip(bars, rs):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.7,
                    f"{100 * r['rate']:.1f}%\n{r['rescued']}/{r['failed']}",
                    ha="center", va="bottom", fontsize=8.2, color="#374151")
    ax.set_xticks(xs)
    ax.set_xticklabels(groups, fontsize=9.5)
    ax.set_ylim(0, 33)
    ax.set_ylabel("Rescued to gold (%)", fontsize=10)
    ax.set_title("(c) GRPO rescue of SFT failures", fontsize=11.5, pad=10)
    ax.grid(axis="y", color="#e5e7eb", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.text(1 + w / 2, 27.8, "2× higher\non near-misses", fontsize=8.2,
            color="#9a3412", ha="center", va="top")

    fig.suptitle("Qwen3 small-model post-training on the Final-200 shopping benchmark",
                 fontsize=14.5, fontweight="bold", y=0.965)
    fig.text(0.5, 0.008,
             "Greedy decoding · seed 42 · 8,192 context · 36 turns · strict = gold_purchase + reward_valid",
             ha="center", fontsize=8.5, color="#6b7280")
    fig.savefig(IMAGES / "final200-results.png", dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------- figure 2
def units(text):
    return sum(2 if ord(ch) > 0x2E7F else 1 for ch in text)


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
    d = parse_obs(obs)
    page = d.get("Page 1 of 8 (Total results: 150; ranks 1-20)")
    total = "?"
    for key, value in d.items():
        if key.startswith("Page ") and "Total results" in value:
            total = value.split("Total results:")[1].split(";")[0].strip()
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
        return f"{total} results · first page ¥{min(prices):.0f}–{max(prices):.0f}"
    return f"{total} results"


def fmt_price(price):
    if " to " in price:
        low, high = price.split(" to ", 1)
        return f"¥{float(low):g}–{float(high):g}"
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
        head = ("√ " if reason == "gold_purchase" else "× ") + \
               f"{reason} · reward {t.get('terminal_utility', 0):+.2f}"
        head += f" · key_options {score.get('key_options', 0):.1f}"
        return head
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
            return f"product detail · selected: {fmt_options(selected)} · {price}"
        avail = d.get("available_options", "{}")
        return f"{title} · {price} · options: {fmt_options(avail)}"
    if page == "information_subpage":
        content = d.get("content", "")
        if content in ("['']", "[]", ""):
            content = "(empty)"
        return f"{d.get('subpage', 'subpage')}: {content}"[:170]
    if page:
        return f"{page} · {obs[:120]}"
    return obs[:150]


def figure_trajectory():
    base = json.loads((TRAJ / "task-2449-base.json").read_text(encoding="utf-8"))
    sft = json.loads((TRAJ / "task-2449-sft.json").read_text(encoding="utf-8"))
    grpo = json.loads((TRAJ / "task-2449-grpo.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(18, 12.6), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 12.6)
    ax.axis("off")

    ax.text(0.55, 12.34, "One shopping task, three checkpoints",
            fontsize=21, fontweight="bold", color="#0f172a", va="top")
    ax.text(0.57, 11.88,
            "Same instruction, same environment, same decoding. Task #2449 from the Final-200 Clean benchmark.",
            fontsize=10.5, color="#64748b", va="top")

    # instruction card
    ax.add_patch(FancyBboxPatch((0.55, 10.52), 16.9, 1.05,
                                boxstyle="round,pad=0.0,rounding_size=0.10",
                                facecolor="#eff6ff", edgecolor="#bfdbfe", lw=1))
    ax.text(0.78, 11.34, "用户需求  ·  condensed milk", fontsize=9,
            color="#1d4ed8", fontweight="bold", va="top")
    ax.text(0.78, 11.06,
            "请帮我推荐一款小份装的炼乳，每包 10–15 g，十五包左右，价格不超过 10 元，可以在家做面包馒头，还能当甜甜的酱涂抹上去。",
            fontsize=10.2, color="#1e293b", va="top")
    ax.text(0.78, 10.70,
            "Find a small-pack condensed milk: 10–15 g per pack, about 15 packs, <= ¥10, for baking and as a sweet spread.",
            fontsize=8.6, color="#64748b", va="top")

    columns = [
        {"x": 0.55, "num": "1", "title": "Base Qwen3-1.7B", "sub": "no post-training",
         "accent": "#64748b", "data": base,
         "banner": ("×  invalid_tool_call  ·  reward −0.65", "#6b7280", None),
         "note": "The base model already knows what to search for, but it has not learned the <tool_call> protocol."},
        {"x": 6.45, "num": "2", "title": "+ LoRA SFT", "sub": "protocol learned, decision wrong",
         "accent": "#dc2626", "data": sft,
         "banner": ("×  wrong_purchase  ·  reward −0.85", "#dc2626", None),
         "note": "SFT teaches the format. It buys a 350 g jar instead of the requested 13 g × 15 pack."},
        {"x": 12.35, "num": "3", "title": "+ GRPO", "sub": "correct product, 6 turns",
         "accent": "#16a34a", "data": grpo,
         "banner": ("√  gold_purchase  ·  reward +1.00", "#16a34a", None),
         "note": "GRPO changes the decision: search the size constraint, open the right SKU, select 13 g × 15, verify, buy."},
    ]

    block_w = 5.45
    for col in columns:
        x = col["x"]
        ax.add_patch(FancyBboxPatch((x, 10.00), 0.42, 0.42,
                                    boxstyle="round,pad=0.0,rounding_size=0.09",
                                    facecolor=col["accent"], edgecolor="none"))
        ax.text(x + 0.21, 10.21, col["num"], ha="center", va="center",
                fontsize=12, fontweight="bold", color="white")
        ax.text(x + 0.55, 10.28, col["title"], fontsize=13, fontweight="bold",
                color="#0f172a", va="center")
        ax.text(x + 0.56, 9.94, col["sub"], fontsize=8.8, color="#64748b", va="center")
        ax.plot([x, x + block_w], [9.76, 9.76], color="#e2e8f0", lw=1)

        y = 9.55
        for step in col["data"]["steps"]:
            if step.get("action"):
                action = f'{step["n"]}  →  ' + call_text(step["action"])
                obs_lines = wrap("← " + obs_summary(step), 74)
            else:
                action = f'{step["n"]}  →  raw model output:'
                obs_lines = wrap(step.get("raw", ""), 72)
                obs_lines += wrap("× invalid_tool_call — " + step.get("parse_error", ""), 74)
            action_lines = wrap(action, 62)
            h = 0.12 + len(action_lines) * 0.195 + len(obs_lines) * 0.178
            ax.add_patch(FancyBboxPatch((x, y - h), block_w, h,
                                        boxstyle="round,pad=0.0,rounding_size=0.055",
                                        facecolor="#f8fafc", edgecolor="#e2e8f0", lw=0.7))
            ax.add_patch(Rectangle((x, y - h), 0.055, h, facecolor=col["accent"], edgecolor="none"))
            ty = y - 0.10
            for line in action_lines:
                ax.text(x + 0.17, ty, line, fontsize=8.9, fontweight="bold",
                        color="#111827", va="top")
                ty -= 0.195
            for line in obs_lines:
                ax.text(x + 0.17, ty, line, fontsize=8.1, color="#475569", va="top")
                ty -= 0.178
            y -= h + 0.115

        # base-model callout
        if col["num"] == "1":
            note_lines = wrap(col["note"], 72)
            h = 0.20 + len(note_lines) * 0.18
            ax.add_patch(FancyBboxPatch((x, y - h), block_w, h,
                                        boxstyle="round,pad=0.0,rounding_size=0.06",
                                        facecolor="#f1f5f9", edgecolor="#cbd5e1",
                                        linestyle="--", lw=0.8))
            ty = y - 0.12
            for line in note_lines:
                ax.text(x + 0.17, ty, line, fontsize=8.4, color="#334155",
                        style="italic", va="top")
                ty -= 0.18
            y -= h + 0.12

        # banner
        text, color, _ = col["banner"]
        ax.add_patch(FancyBboxPatch((x, 1.12), block_w, 0.42,
                                    boxstyle="round,pad=0.0,rounding_size=0.07",
                                    facecolor=color, edgecolor="none"))
        ax.text(x + block_w / 2, 1.33, text, ha="center", va="center",
                fontsize=10, fontweight="bold", color="white")

    # takeaway strip
    ax.add_patch(FancyBboxPatch((0.55, 1.86), 16.9, 0.92,
                                boxstyle="round,pad=0.0,rounding_size=0.08",
                                facecolor="#fff7ed", edgecolor="#fdba74", lw=1))
    ax.text(0.78, 2.64, "Why this matters", fontsize=8.8, color="#c2410c",
            fontweight="bold", va="top")
    ax.text(0.78, 2.38,
            "SFT teaches the model how to call tools. GRPO teaches it which product to buy.",
            fontsize=10.6, color="#7c2d12", fontweight="bold", va="top")
    ax.text(0.78, 2.08,
            "The base model's JSON is semantically right but protocol-invalid; SFT fixes the wrapper; GRPO fixes the SKU decision.",
            fontsize=8.5, color="#9a3412", va="top")

    ax.text(0.55, 0.52,
            "Final-200 Clean · greedy decoding · 8,192 context · 1,024 observation tokens · max 36 turns.  "
            "Observations are abbreviated for readability; tool calls and rewards are verbatim.",
            fontsize=8.2, color="#64748b", va="top")
    ax.text(0.55, 0.26,
            "The full transcripts are in docs/trajectories/; the adapters used here are outputs/sft-17b/final and outputs/grpo-17b/final.",
            fontsize=8.2, color="#94a3b8", va="top")

    fig.savefig(IMAGES / "trajectory-2449.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    figure_results()
    figure_trajectory()
    print("wrote", IMAGES / "final200-results.png")
    print("wrote", IMAGES / "trajectory-2449.png")
