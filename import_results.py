"""Import measured results from Colab. Never unpack or publish model files."""
import ast
import csv
import io
import json
import math
from pathlib import Path
import re
import sys
import tempfile
import zipfile

from experiment import PLANS
import plot_results

ROOT = Path("results")
TARGETS = ("box_target_strong","qpos_strong")
REPEATS = ("baseline","short_250","max_iters_500")

def curve_from_log(archive):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    with tempfile.TemporaryDirectory() as folder:
        for i,p in enumerate(archive.infolist()):
            if "tfevents" in p.filename and p.file_size < 100_000_000:
                Path(folder,f"events.out.tfevents.{i:04d}").write_bytes(archive.read(p))
        ev = EventAccumulator(folder, size_guidance={"scalars":0}).Reload()
        tag = next(t for t in ev.Tags()["scalars"] if t.lower() in ("training/mean_reward","train/mean_reward"))
        return [(v.step,v.value) for v in ev.Scalars(tag)]

def parse_notebook(path):
    for c in json.loads(path.read_text(encoding="utf8"))["cells"]:
        s = "".join("".join(o.get("text",[])) for o in c.get("outputs",[]))
        pattern = "|".join(TARGETS+REPEATS) if "Контрольный повтор" in s else "|".join(TARGETS)
        for m in re.finditer(r'\{\s*"name"\s*:\s*"('+pattern+')"',s):
            info, end = json.JSONDecoder().raw_decode(s,m.start())
            lines = s[end:].strip().splitlines()
            if not lines or not lines[0].startswith("seed,reward,"): continue
            match = re.search(info["name"]+r" curve (\[.*?\])",s[end:])
            if match:
                yield info, "\n".join(lines[:11]), ast.literal_eval(match[1])

def validate(info, raw, curve):
    name = info["name"]
    steps,weights = PLANS[name]
    rows = list(csv.DictReader(io.StringIO(raw)))
    if (name not in TARGETS+REPEATS or info["iterations"] != steps or info["weights"] != weights
        or info["episodes"]!=10 or not 0 < float(info["wall_seconds"]) < 1e6
        or [int(r["seed"]) for r in rows] != list(range(42,52))
        or sum(int(r["grasp"]) for r in rows)!=info["grasps"]
        or sum(int(r["success"]) for r in rows)!=info["successes"]):
        raise ValueError("Settings, seeds or counts mismatch")
    for r in rows:
        d = float(r["distance_m"])
        if (set(r) != {"seed","reward","distance_m","grasp","success"} or not math.isfinite(d)
            or not math.isfinite(float(r["reward"])) or d<0 or int(r["grasp"]) not in (0,1)
            or int(r["success"])!=int(d<.05)):
            raise ValueError(r)
    if (not curve or any(type(s)!=int or not math.isfinite(y) for s,y in curve)
        or [s for s,y in curve] != sorted(set(s for s,y in curve))
        or curve[-1][0] != info["metric_step"] or curve[-1][0] != steps-1
        or not math.isclose(curve[-1][1],info["mean_reward"],abs_tol=.001)):
        raise ValueError("Training curve does not match the measurement")
    return rows

def store(info, raw, curve):
    rows = validate(info,raw,curve)
    folder = (ROOT/"repeats" if info["name"] in REPEATS else ROOT)/info["name"]
    folder.mkdir(exist_ok=True,parents=True)
    summary = folder/"summary.json"
    if summary.exists() and (json.loads(summary.read_text())!=info or plot_results.records(folder/"episodes.csv")!=rows):
        raise ValueError("Refusing to mix distinct runs")
    summary.write_text(json.dumps(info,indent=2)+"\n")
    with (folder/"episodes.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=["seed","reward","grasp","success","distance_m"],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    # RSL-RL starts logging only after the first episode has ended.
    complete = [s for s,v in curve]==list(range(curve[0][0], info["iterations"])) and curve[0][0]<10
    dest = folder/("reward.csv" if complete else "reward_excerpt.csv")
    dest.write_text("step,mean_reward\n"+"".join(f"{s},{v}\n" for s,v in curve),newline="\n")

def repeats():
    from matplotlib import pyplot as plt
    measured = [k for k in REPEATS if (ROOT/"repeats"/k/"summary.json").is_file()]
    if not measured:
        return ""
    lines = ["","## Контрольные повторы", "",
             "В новой сессии заново обучены независимые политики с теми же настройками. Каждая кривая относится только к повтору, указанному в этой таблице. Исходные результаты выше сохранены отдельно.", "",
             "| Повтор | Время, с | Награда | Захваты | Доставки | Изменение числа доставок |",
             "|---|---:|---:|---:|---:|---:|"]
    fig, ax=plt.subplots(figsize=(9,4),layout="constrained")
    for name in measured:
        p = ROOT/"repeats"/name
        info = json.loads((p/"summary.json").read_text())
        original = json.loads((ROOT/name/"summary.json").read_text())
        source = p/"reward.csv"
        if not source.exists():
            source = p/"reward_excerpt.csv"
        curve = plot_results.records(source)
        points = [(int(v["step"]),float(v["mean_reward"])) for v in curve]
        validate(info,(p/"episodes.csv").read_text(),points)
        caption = f"{name} · {len(points)} точек"
        ax.plot(*zip(*points),label=caption)
        change = info["successes"]-original["successes"]
        lines.append(f"| [{name}](results/repeats/{name}/episodes.csv) | {info['wall_seconds']:.2f} | {info['mean_reward']:.2f} | {info['grasps']}/10 | {info['successes']}/10 | {change:+d} |")
    ax.set(xlabel="Итерация",ylabel="Средняя награда",title="Повторные запуски PPO при штатных весах награды")
    ax.legend()
    ax.grid(alpha=.25)
    fig.savefig(ROOT/"repeats/comparison.png",dpi=145)
    plt.close(fig)
    return "\n".join(lines+["","![Награда в контрольных повторах](results/repeats/comparison.png)",""])

def report():
    path = Path("README.md")
    md = path.read_text(encoding="utf8")
    notes = []
    for name in TARGETS:
        folder = ROOT/name
        if not (folder/"summary.json").exists(): continue
        info = json.loads((folder/"summary.json").read_text())
        rows = plot_results.records(folder/"episodes.csv")
        mean = sum(float(r["distance_m"]) for r in rows)*100
        ok,g = info["successes"],info["grasps"]
        reward,seconds,mm = [f"{v:.2f}".replace(".",",") for v in (info["mean_reward"],info["wall_seconds"],mean)]
        line = next(l for l in md.splitlines() if l.startswith("| "+name+" |"))
        md = md.replace(line, "|".join(line.split("|")[:3])+f"| {reward} | {ok}/10 | {seconds} | Захваты {g}/10, средняя ошибка {mm} мм |")
        verdict = "совпадает с baseline" if ok==10 else f"меньше, чем у baseline, на {10-ok} из 10"
        notes.append(f"**[{name}](results/{name}/episodes.csv)**. Число доставок {verdict}. "
                     f"Попыток без подъёма — {10-g}. Средняя конечная ошибка равна {mm} мм при 7,84 мм у baseline.")
        if name=="box_target_strong" and ok==0 and g==0:
            notes.append("Из 998 значений в журнале среднее первых ста (шаги 3–102) равно 442,89, последних ста (901–1000) — 1 047,86. Для графика сохранены первая точка и далее каждая десятая итерация. При 1 001 итерации минимальная конечная ошибка составила 228,26 мм при допуске 50 мм. Усиление награды за близость куба к цели в этом опыте не помогло освоить захват. Для оценки устойчивости эффекта потребовались бы дополнительные запуски с разными seed обучения.")
        if name=="qpos_strong" and ok==0 and g==0:
            notes.append("В журнале qpos_strong среднее первых ста значений равно 3 930,45, последних ста — 4 535,26. После 300-й итерации кривая почти вышла на плато. Для графика взята та же выборка шагов, что и для box_target_strong. Сильное поощрение целевой позы позволяет получить большую награду даже без переноса куба. Это согласуется с результатами инференса. Чтобы подтвердить, какую позу удерживал робот, нужно проверить траектории суставов.")
    if all((ROOT/n/"episodes.csv").exists() for n in TARGETS):
        a,b = [plot_results.records(ROOT/n/"episodes.csv") for n in TARGETS]
        gap = max(abs(float(i["distance_m"])-float(j["distance_m"]))*1000 for i,j in zip(a,b))
        if gap < 0.001:
            notes.append("При двух изменениях весов конечные расстояния попарно совпадают с точностью до 0,001 мм на всех десяти стартах. Сходное конечное положение куба при разных наградах показывает, почему важна отдельная проверка доставки. По этим расстояниям нельзя судить о совпадении движений руки.")
    if not notes:
        extra = repeats()
        if not extra:
            raise ValueError("Нет завершённых запусков")
        md = md.split("## Контрольные повторы")[0].rstrip()+"\n"+extra
        path.write_text(md,encoding="utf8",newline="\n")
        return
    mark = "## Изменение весов награды"
    md = md.split("## Контрольные повторы")[0].split(mark)[0].rstrip()+"\n\n"+mark+"\n\n"+"\n\n".join(notes)
    md += "\n\nПри изменении коэффициента меняется шкала суммарной награды. Поэтому полезность изменения оцениваю по доставкам и расстояниям в исходной задаче. При исходных 10/10 обнаружить улучшение SR на этих стартах невозможно. Для проверки переносимости нужны дополнительные независимые старты.\n"
    path.write_text(md+repeats(),encoding="utf8",newline="\n")
    plot_results.main()

if __name__=="__main__":
    for item in map(Path,sys.argv[1:]):
        if item.suffix==".ipynb":
            for args in parse_notebook(item):
                store(*args)
        else:
            with zipfile.ZipFile(item) as archive:
                info = json.loads(archive.read("summary.json"))
                raw = archive.read("episodes.csv").decode()
                if "reward.csv" in archive.namelist():
                    curve=[(int(r["step"]),float(r["mean_reward"])) for r in csv.DictReader(io.StringIO(archive.read("reward.csv").decode()))]
                else:
                    curve=curve_from_log(archive)
                store(info,raw,curve)
    report()
