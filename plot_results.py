"""Validate the ten paired rollouts, then draw observed distances and rewards."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from experiment import PLANS

def records(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))

def main():
    root = Path("results")
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout="constrained")
    for i, (name, (steps, weights)) in enumerate(PLANS.items()):
        path = root / name
        if not (path / "summary.json").exists():
            continue
        data = records(path / "episodes.csv")
        info = json.loads((path / "summary.json").read_text())
        assert info["name"] == name and info["iterations"] == steps and info["weights"] == weights
        x = [int(row["seed"]) for row in data]
        y = [float(row["distance_m"])*1000 for row in data]
        assert x == list(range(42,52)) and len(data) == info["episodes"]
        assert sum(int(r["grasp"]) for r in data) == info["grasps"]
        assert all((v < 50) == bool(int(row["success"])) for row,v in zip(data,y))
        assert sum(v < 50 for v in y) == info["successes"]
        print(name, "mean distance (mm)", round(sum(y)/len(y), 2))
        axes[0].scatter(x, y, color=["#167d6e","#d75d33","#a23060","#8652be","#295589"][i],
                        marker=["o","s","^","P","x"][i], s=49, label=f"{name}   {info['successes']}/10")
    axes[0].axhline(50, color="#455462", ls="--", lw=1, label="Допуск 50 мм")
    axes[0].set(title="Расстояние от куба до цели в конце эпизода", xticks=x, xlabel="Seed", ylabel="Расстояние, мм")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1,1), frameon=False)
    for i, name in enumerate(PLANS):
        path = root / name / "reward.csv"
        if not path.exists():
            path = path.with_name("reward_excerpt.csv")
        if not path.exists():
            continue
        pts = records(path)
        axes[1].plot([int(p["step"]) for p in pts], [float(p["mean_reward"]) for p in pts],
                     color=["#167d6e","#d75d33","#a23060","#8652be","#295589"][i],
                     marker="o" if len(pts)<100 else None,ms=3,label=name)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1,1), frameon=False)
    axes[1].set(title="Награда по доступным записям · у каждого варианта своя шкала", xlabel="Итерация", ylabel="Средняя награда")
    import matplotlib
    matplotlib.rcParams["svg.hashsalt"] = "Panda"
    for ax in axes:
        ax.grid(True, color="#dde3e8")
        ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    path = root / "comparison.svg"
    fig.savefig(path, metadata={"Date":None})
    plt.close(fig)
    data = path.read_text(encoding="utf8")
    path.write_text("\n".join(s.rstrip() for s in data.splitlines())+"\n",encoding="utf8",newline="\n")

if __name__ == "__main__":
    main()
