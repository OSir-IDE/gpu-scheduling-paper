import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
C = {"Statico (FIFO)": "#eb6834", "Continuous FCFS": "#2a78d6", "Workload-aware SPF": "#1baf7a", "SPF oracle": "#eda100"}
MK = {"Statico (FIFO)": "s", "Continuous FCFS": "o", "Workload-aware SPF": "^", "SPF oracle": "D"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#555"})
cv = pd.read_csv("risultati/sim_curve.csv"); nm = pd.read_csv("risultati/sim_N_min.csv")
# Fig 1: SLO attainment vs GPU, domanda osservata
fig, ax = plt.subplots(figsize=(7, 4))
d = cv[cv.scale == 1.0]
for p, g in d.groupby("policy", sort=False):
    ax.plot(g.N*8, 100*g.slo_attainment, lw=2, color=C[p], marker=MK[p], ms=7, label=p, markeredgecolor="white")
ax.axhline(95, color="#888", ls="--", lw=1); ax.text(ax.get_xlim()[1], 95.5, "target 95%", ha="right", va="bottom", color="#555", fontsize=9)
ax.annotate("Continuous FCFS, SPF e SPF oracle\nsono sovrapposte (differenza < 0,5 punti)", xy=(40, 97), xytext=(80, 86), fontsize=9, color="#333", arrowprops=dict(arrowstyle="-", color="#888", lw=1))
ax.set_xlabel("GPU H100 (repliche da 8)"); ax.set_ylabel("Richieste entro SLO (%)")
ax.set_title("Qwen2.5-72B, domanda osservata: quota di richieste che rispetta lo SLO", loc="left", fontsize=11)
ax.set_ylim(0, 102); ax.grid(axis="y", color="#e5e5e5"); ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig("risultati/fig1_slo_vs_gpu.png", dpi=200)
# Fig 2: GPU minime vs crescita domanda
fig, ax = plt.subplots(figsize=(7, 4))
pol = list(C); sc = sorted(nm.scale.unique()); w = 0.8/len(pol)
for i, p in enumerate(pol):
    g = nm[nm.policy == p].set_index("scale").reindex(sc)
    xs = [j + (i - (len(pol)-1)/2)*w for j in range(len(sc))]
    bars = ax.bar(xs, g.GPU.fillna(0), width=w*0.92, color=C[p], label=p)
    for x, v in zip(xs, g.GPU):
        ax.text(x, (v if v == v else 0) + 1, ">496" if v != v else f"{int(v)}", ha="center", va="bottom", fontsize=8, color="#333")
ax.set_xticks(range(len(sc))); ax.set_xticklabels([f"+{int((s-1)*100)}%" if s > 1 else "osservata" for s in sc])
ax.set_xlabel("Domanda"); ax.set_ylabel("GPU H100 minime (SLO 95%)")
ax.set_title("GPU necessarie per politica di scheduling e crescita della domanda", loc="left", fontsize=11)
ax.grid(axis="y", color="#e5e5e5"); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8, loc="upper left")
fig.tight_layout(); fig.savefig("risultati/fig2_gpu_vs_domanda.png", dpi=200)
print(nm.pivot(index="policy", columns="scale", values="GPU").to_string())
