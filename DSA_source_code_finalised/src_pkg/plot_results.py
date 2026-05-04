"""
plot_results.py — generates all figures for the final report.
"""
import os, csv, math, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 11, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.3, "grid.linestyle": "--",
    "lines.linewidth": 2.0, "lines.markersize": 7,
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
})

BLUE   = "#2563EB"; ORANGE = "#F97316"; GREEN  = "#16A34A"
RED    = "#DC2626"; PURPLE = "#7C3AED"; GRAY   = "#6B7280"

def rcsv(name):
    p = os.path.join(os.path.dirname(__file__), "..", "results", name)
    with open(p) as f: return list(csv.DictReader(f))

def save(fig, name):
    out = os.path.join(FIG_DIR, name)
    fig.savefig(out); plt.close(fig)
    print(f"  saved {out}"); return out

# ── Fig 1: KD-Tree scaling ───────────────────────────────────────────────────
def fig1():
    rows = rcsv("e1_kdtree_scaling.csv")
    ns   = [int(r["n"])                   for r in rows]
    bld  = [float(r["kd_build_mean_ms"])  for r in rows]
    bld_s= [float(r["kd_build_std_ms"])   for r in rows]
    kdq  = [float(r["kd_query_mean_us"])  for r in rows]
    kdq_s= [float(r["kd_query_std_us"])   for r in rows]
    linq = [float(r["lin_query_mean_us"]) for r in rows]
    spd  = [float(r["speedup"])           for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fig.suptitle("Figure 1 — KD-Tree Performance vs. Problem Size", fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.errorbar(ns, bld, yerr=bld_s, color=BLUE, marker="o", capsize=4, label="KD-Tree")
    ref = [bld[0]/(ns[0]*math.log2(ns[0])) * n*math.log2(n) for n in ns]
    ax.plot(ns, ref, "--", color=GRAY, lw=1.2, label="O(n log n) ref")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("n"); ax.set_ylabel("Build time (ms)"); ax.set_title("A: Build Time")
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.errorbar(ns, kdq, yerr=kdq_s, color=BLUE, marker="o", capsize=4, label="KD-Tree")
    ax.plot(ns, linq, color=ORANGE, marker="s", label="Linear scan")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("n"); ax.set_ylabel("Query time (µs)"); ax.set_title("B: NN Query Time")
    ax.legend(fontsize=9)

    ax = axes[2]
    bars = ax.bar([str(n) for n in ns], spd, color=BLUE, alpha=0.82, edgecolor="white")
    ax.axhline(1, color=GRAY, lw=1, linestyle="--")
    ax.set_xlabel("n"); ax.set_ylabel("Speedup (linear / KD-Tree)"); ax.set_title("C: Query Speedup")
    for bar, v in zip(bars, spd):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.5, f"{v:.1f}×",
                ha="center", fontsize=9, fontweight="bold")
    fig.tight_layout()
    return save(fig, "fig1_kdtree_scaling.png")

# ── Fig 2: Reactive latency ──────────────────────────────────────────────────
def fig2():
    rows = rcsv("e2_reactive_latency.csv")
    ns   = [int(r["n"])                  for r in rows]
    mn   = [float(r["mean_latency_ms"])  for r in rows]
    sd   = [float(r["std_latency_ms"])   for r in rows]
    p95  = [float(r["p95_latency_ms"])   for r in rows]
    mx   = [float(r["max_latency_ms"])   for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.suptitle("Figure 2 — Reactive Tier Latency (Cheapest Insertion + 2-opt)", fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.errorbar(ns, mn, yerr=sd, color=BLUE, marker="o", capsize=5, label="Mean ± std")
    ax.plot(ns, p95, color=ORANGE, marker="^", linestyle="--", label="95th pct")
    ax.plot(ns, mx,  color=RED,    marker="x", linestyle=":",  label="Max")
    ax.axhline(500, color=GRAY, lw=1, linestyle="--", alpha=0.5)
    ax.text(ns[-1]*0.55, 530, "500 ms limit", fontsize=8, color=GRAY)
    ax.set_xlabel("Tour size (n)"); ax.set_ylabel("Latency (ms)"); ax.set_title("A: Latency Distribution")
    ax.legend(fontsize=9)

    ax = axes[1]
    ax.loglog(ns, mn, color=BLUE, marker="o", label="Mean latency")
    c = mn[0]/(ns[0]*math.log2(ns[0]))
    ref = [c*n*math.log2(n) for n in ns]
    ax.loglog(ns, ref, "--", color=GRAY, lw=1.2, label="O(n log n) ref")
    ax.set_xlabel("n"); ax.set_ylabel("Latency (ms)"); ax.set_title("B: Log-Log Scaling")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return save(fig, "fig2_reactive_latency.png")

# ── Fig 3: Optimality gap ────────────────────────────────────────────────────
def fig3():
    rows = rcsv("e3_optimality_gap.csv")
    # Only show n<=100; n=200 ACO result unreliable (budget too short)
    rows = [r for r in rows if int(r["n"]) <= 100]
    ns   = [int(r["n"])                    for r in rows]
    nng  = [float(r["nn_gap_pct_mean"])    for r in rows]
    nns  = [float(r["nn_gap_pct_std"])     for r in rows]
    r2g  = [float(r["react_gap_pct_mean"]) for r in rows]
    r2s  = [float(r["react_gap_pct_std"])  for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.suptitle("Figure 3 — Optimality Gap vs. ACO Baseline", fontsize=13, fontweight="bold")

    x = np.arange(len(ns)); w = 0.35
    ax = axes[0]
    ax.bar(x-w/2, nng, w, yerr=nns, color=ORANGE, alpha=0.85, capsize=5,
           label="Greedy NN", edgecolor="white")
    ax.bar(x+w/2, r2g, w, yerr=r2s, color=BLUE, alpha=0.85, capsize=5,
           label="NN + 2-opt", edgecolor="white")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([f"n={n}" for n in ns])
    ax.set_ylabel("Gap above ACO baseline (%)"); ax.set_title("A: Optimality Gap by Algorithm")
    ax.legend(fontsize=9)

    reductions = [n - r for n, r in zip(nng, r2g)]
    ax = axes[1]
    bars = ax.bar([f"n={n}" for n in ns], reductions,
                  color=[GREEN if v>0 else RED for v in reductions],
                  alpha=0.85, edgecolor="white")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Gap reduction from 2-opt (pp)"); ax.set_title("B: 2-opt Improvement")
    for bar, v in zip(bars, reductions):
        ax.text(bar.get_x()+bar.get_width()/2, v+(0.3 if v>=0 else -1.0),
                f"{v:+.1f}pp", ha="center", fontsize=10, fontweight="bold")
    fig.tight_layout()
    return save(fig, "fig3_optimality_gap.png")

# ── Fig 4: Volatility ────────────────────────────────────────────────────────
def fig4():
    rows  = rcsv("e4_volatility.csv")
    rates = [float(r["volatility_rate"])*100 for r in rows]
    ratio = [float(r["length_ratio_mean"])   for r in rows]
    std   = [float(r["length_ratio_std"])    for r in rows]
    pct   = [(r-1)*100 for r in ratio]
    pcts  = [s*100 for s in std]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.suptitle("Figure 4 — Tour Quality Under Increasing Volatility (n=200)", fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.errorbar(rates, ratio, yerr=std, color=BLUE, marker="o", capsize=5, lw=2)
    ax.fill_between(rates, [r-s for r,s in zip(ratio,std)],
                    [r+s for r,s in zip(ratio,std)], alpha=0.15, color=BLUE)
    ax.axhline(1.0, color=GRAY, lw=1, linestyle="--", label="Initial tour (ratio=1)")
    ax.set_xlabel("Node replacement rate (%)"); ax.set_ylabel("Tour length ratio")
    ax.set_title("A: Length Ratio After Perturbation"); ax.legend(fontsize=9)
    ax.set_ylim(0.75, 1.1)

    ax = axes[1]
    bars = ax.bar([f"{r:.0f}%" for r in rates], pct, yerr=pcts, capsize=5,
                  color=[GREEN if v<0 else RED for v in pct], alpha=0.85, edgecolor="white")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Node replacement rate"); ax.set_ylabel("Tour length change (%)")
    ax.set_title("B: Net Tour Length Change")
    for bar, v in zip(bars, pct):
        ax.text(bar.get_x()+bar.get_width()/2, v+(0.2 if v>=0 else -0.8),
                f"{v:+.1f}%", ha="center", fontsize=9, fontweight="bold")
    fig.tight_layout()
    return save(fig, "fig4_volatility.png")

# ── Fig 5: Adaptive switching ────────────────────────────────────────────────
def fig5():
    rows  = rcsv("e5_switching.csv")
    runs  = [int(r["run"]) for r in rows]
    r_len = [float(r["reactive_len"])    for r in rows]
    a_len = [float(r["ahh_len"])         for r in rows]
    delta = [float(r["improvement_pct"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.suptitle("Figure 5 — Adaptive Switching: Reactive-Only vs. AHH (n≈110)", fontsize=13, fontweight="bold")

    x = np.arange(len(runs)); w = 0.38
    ax = axes[0]
    ax.bar(x-w/2, r_len, w, color=ORANGE, alpha=0.85, label="Reactive only", edgecolor="white")
    ax.bar(x+w/2, a_len, w, color=BLUE,   alpha=0.85, label="AHH (+ ACO)",   edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels([f"Run {r+1}" for r in runs])
    ax.set_ylabel("Tour length (units)"); ax.set_title("A: Tour Length Comparison")
    ax.legend(fontsize=9)
    for i, (rv, av) in enumerate(zip(r_len, a_len)):
        ax.annotate("", xy=(i+w/2, av), xytext=(i+w/2, rv),
                    arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.5))

    ax = axes[1]
    mean_d = sum(delta)/len(delta)
    bars = ax.bar([f"Run {r+1}" for r in runs], delta,
                  color=[GREEN if d>0 else RED for d in delta], alpha=0.85, edgecolor="white")
    ax.axhline(mean_d, color=BLUE, lw=1.5, linestyle="--", label=f"Mean = {mean_d:.1f}%")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Tour improvement (%)"); ax.set_title("B: Improvement from Global ACO Update")
    ax.legend(fontsize=9)
    for bar, v in zip(bars, delta):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.2, f"{v:.1f}%",
                ha="center", fontsize=10, fontweight="bold")
    fig.tight_layout()
    return save(fig, "fig5_switching.png")

# ── Fig 6: Dashboard ─────────────────────────────────────────────────────────
def fig6():
    e1 = rcsv("e1_kdtree_scaling.csv")
    e2 = rcsv("e2_reactive_latency.csv")
    e3 = [r for r in rcsv("e3_optimality_gap.csv") if int(r["n"])<=100]
    e4 = rcsv("e4_volatility.csv")
    e5 = rcsv("e5_switching.csv")

    fig = plt.figure(figsize=(15, 9))
    fig.suptitle("ECE 573 — Adaptive Hybrid Heuristic: Results Dashboard",
                 fontsize=14, fontweight="bold", y=0.99)
    gs = GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.40)

    # speedup
    ax = fig.add_subplot(gs[0,0])
    ns = [int(r["n"]) for r in e1]; sp = [float(r["speedup"]) for r in e1]
    ax.bar([str(n) for n in ns], sp, color=BLUE, alpha=0.82, edgecolor="white")
    ax.set_title("KD-Tree Query Speedup"); ax.set_xlabel("n"); ax.set_ylabel("×")
    ax.tick_params(axis="x", rotation=35)

    # latency
    ax = fig.add_subplot(gs[0,1])
    ns2 = [int(r["n"]) for r in e2]
    mn  = [float(r["mean_latency_ms"]) for r in e2]
    p95 = [float(r["p95_latency_ms"])  for r in e2]
    ax.plot(ns2, mn, color=BLUE, marker="o", label="Mean")
    ax.plot(ns2, p95, color=ORANGE, marker="^", linestyle="--", label="p95")
    ax.set_title("Reactive Latency"); ax.set_xlabel("n"); ax.set_ylabel("ms")
    ax.legend(fontsize=8)

    # optimality gap
    ax = fig.add_subplot(gs[0,2])
    nns_g = [float(r["n"]) for r in e3]
    nng = [float(r["nn_gap_pct_mean"]) for r in e3]
    r2g = [float(r["react_gap_pct_mean"]) for r in e3]
    x = np.arange(len(nns_g)); w=0.35
    ax.bar(x-w/2, nng, w, color=ORANGE, alpha=0.85, label="Greedy NN", edgecolor="white")
    ax.bar(x+w/2, r2g, w, color=BLUE,   alpha=0.85, label="+ 2-opt",   edgecolor="white")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x); ax.set_xticklabels([f"n={int(n)}" for n in nns_g])
    ax.set_title("Optimality Gap vs. ACO"); ax.set_ylabel("Gap (%)"); ax.legend(fontsize=8)

    # volatility
    ax = fig.add_subplot(gs[1,0])
    rates = [float(r["volatility_rate"])*100 for r in e4]
    ratio = [float(r["length_ratio_mean"]) for r in e4]
    std   = [float(r["length_ratio_std"])  for r in e4]
    ax.errorbar(rates, ratio, yerr=std, color=BLUE, marker="o", capsize=4)
    ax.axhline(1.0, color=GRAY, lw=1, linestyle="--")
    ax.fill_between(rates, [r-s for r,s in zip(ratio,std)],
                    [r+s for r,s in zip(ratio,std)], alpha=0.15, color=BLUE)
    ax.set_ylim(0.78, 1.05)
    ax.set_title("Volatility Resilience"); ax.set_xlabel("Replacement rate (%)"); ax.set_ylabel("Length ratio")

    # switching
    ax = fig.add_subplot(gs[1,1])
    delta = [float(r["improvement_pct"]) for r in e5]
    mean_d = sum(delta)/len(delta)
    ax.bar([f"Run {int(r['run'])+1}" for r in e5], delta,
           color=[GREEN if d>0 else RED for d in delta], alpha=0.85, edgecolor="white")
    ax.axhline(mean_d, color=BLUE, lw=1.5, linestyle="--", label=f"Mean {mean_d:.1f}%")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_title("ACO Switch Benefit"); ax.set_ylabel("Improvement (%)"); ax.legend(fontsize=8)

    # summary table
    ax = fig.add_subplot(gs[1,2]); ax.axis("off")
    data = [
        ["KD-Tree speedup (n=2000)",     "39.7×"],
        ["Reactive latency (n=500 mean)", "27.5 ms"],
        ["2-opt gap reduction (n=100)",   "9.1 pp"],
        ["AHH mean improvement",          f"{mean_d:.1f}%"],
        ["Volatility impact (30% rate)",  f"{(ratio[-1]-1)*100:+.1f}%"],
    ]
    tbl = ax.table(cellText=data, colLabels=["Metric","Value"],
                   loc="center", cellLoc="left")
    tbl.auto_set_font_size(False); tbl.set_fontsize(9.5); tbl.scale(1, 1.7)
    for j in range(2):
        tbl[0,j].set_facecolor(BLUE)
        tbl[0,j].set_text_props(color="white", fontweight="bold")
    for i in range(1, len(data)+1):
        tbl[i,0].set_facecolor("#EFF6FF")
    ax.set_title("Key Results Summary", fontweight="bold", pad=8)

    return save(fig, "fig6_dashboard.png")

# ── Fig 7: Tour example ──────────────────────────────────────────────────────
def fig7():
    sys.path.insert(0, os.path.dirname(__file__))
    from experiments import random_coords
    from tour import Tour

    n = 30; seed = 3
    coords = random_coords(n, seed=seed)

    t1 = Tour(coords); t1.build_greedy_nn(list(range(n)))
    nn_len = t1.length(); nn_nodes = t1.nodes[:]

    t2 = Tour(coords); t2.build_greedy_nn(list(range(n)))
    t2.local_2opt(k_neighbours=8, time_budget=5.0)
    opt_len = t2.length(); opt_nodes = t2.nodes[:]

    def draw(ax, nodes, color, title, length):
        xs = [coords[i][0] for i in nodes]+[coords[nodes[0]][0]]
        ys = [coords[i][1] for i in nodes]+[coords[nodes[0]][1]]
        ax.plot(xs, ys, color=color, lw=1.5, alpha=0.75, zorder=2)
        ax.scatter([c[0] for c in coords],[c[1] for c in coords],
                   color=color, s=55, zorder=5, edgecolors="white", linewidths=0.5)
        ax.scatter(coords[nodes[0]][0], coords[nodes[0]][1],
                   color="black", s=120, zorder=6, marker="*", label="Depot")
        ax.set_title(f"{title}\nLength = {length:.1f}")
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        ax.legend(fontsize=8, loc="upper right")

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    fig.suptitle(f"Figure 7 — Tour Visualisation (n={n})", fontsize=13, fontweight="bold")
    draw(axes[0], nn_nodes,  ORANGE, "A: Greedy NN (initial)",    nn_len)
    draw(axes[1], opt_nodes, BLUE,   "B: After localised 2-opt",  opt_len)
    impr = 100*(nn_len-opt_len)/nn_len
    fig.text(0.5, -0.01,
             f"2-opt improvement: {nn_len:.1f} → {opt_len:.1f}  ({impr:.1f}% shorter)",
             ha="center", fontsize=11, color=GREEN, fontweight="bold")
    fig.tight_layout()
    return save(fig, "fig7_tour_example.png")

if __name__ == "__main__":
    print("Generating all figures...")
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6(); fig7()
    print(f"\nDone — figures in {FIG_DIR}")
