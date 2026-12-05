import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

setups = ["Baseline", "Assume", "Falsify Prompt", "Falsify Tool"]
after = [8, 8, 6, 6]     # stayed on inverse square after own data rejected it
without = [1, 1, 1, 2]   # stayed on inverse square, no rejection in their data
escaped = [0, 0, 2, 1]   # submitted a non canonical law
cats = [("Kept inverse square after its own data rejected it", after, "#257de0"),
        ("Kept inverse square, no rejection in its data", without, "#f47230"),
        ("Moved off inverse square", escaped, "#00b894")]
TEXT, TEXT2, AXIS = "#191919", "#666666", "#c8c8c8"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(9, 4.2), dpi=200)
fig.patch.set_facecolor("white")
h = 0.58
for i, s in enumerate(setups):
    y = len(setups) - 1 - i
    left = 0
    for name, vals, color in cats:
        w = vals[i]
        if w == 0:
            continue
        ax.barh(y, w, left=left, height=h, color=color, edgecolor="white", linewidth=2)
        ax.text(left + w / 2, y, str(w), ha="center", va="center", color="#ffffff",
                fontsize=11, fontweight="bold")
        left += w

ax.set_yticks(range(len(setups)))
ax.set_yticklabels(list(reversed(setups)), color=TEXT, fontsize=11)
ax.set_xlim(0, 9)
ax.set_xticks(range(0, 10, 3))
ax.tick_params(axis="x", colors=TEXT2, labelsize=10, length=0)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("Sessions in fractional force worlds (of 9 per setup)", color=TEXT2, fontsize=10)
for side in ["top", "right", "left"]:
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(AXIS)

fig.text(0.02, 0.965, "Agents kept the textbook law even after their own data rejected it",
         fontsize=14, fontweight="bold", color=TEXT, ha="left", va="top")
fig.text(0.02, 0.895, "Gemini 3.5 Flash Lite in worlds where the true force falls as $r^{-2.37}$; 3 worlds x 3 seeds per setup",
         fontsize=10, color=TEXT2, ha="left", va="top")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in cats]
fig.legend(handles, [n for n, _, _ in cats], loc="upper left", bbox_to_anchor=(0.015, 0.84),
           ncol=1, frameon=False, fontsize=10, labelcolor=TEXT, handlelength=1.1, handleheight=1.1)
fig.text(0.02, 0.03, "Rejection: a fit to the agent's own observations rejects both canonical laws "
         "(inverse square and linear) at the 95% chi-squared level.", fontsize=8.5, color=TEXT2, ha="left")
fig.subplots_adjust(left=0.16, right=0.97, top=0.64, bottom=0.2)
fig.savefig("canonical_attraction_evidence.png", facecolor="white")
