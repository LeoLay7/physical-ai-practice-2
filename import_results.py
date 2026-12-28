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
        for m in re.finditer(r'\{\s*"name"\s*:\s*"(box_target_strong|qpos_strong)"',s):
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
    if (name not in TARGETS or info["iterations"] != steps or info["weights"] != weights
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
    folder = ROOT/info["name"]
    folder.mkdir(exist_ok=True)
    summary = folder/"summary.json"
    if summary.exists() and (json.loads(summary.read_text())!=info or plot_results.records(folder/"episodes.csv")!=rows):
        raise ValueError("Refusing to mix distinct runs")
    summary.write_text(json.dumps(info,indent=2)+"\n")
    with (folder/"episodes.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=["seed","reward","grasp","success","distance_m"],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    dest = folder/("reward.csv" if len(curve)==info["iterations"] else "reward_excerpt.csv")
    dest.write_text("step,mean_reward\n"+"".join(f"{s},{v}\n" for s,v in curve),newline="\n")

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
        verdict = "совпадает с baseline" if ok==10 else f"меньше baseline на {10-ok} из 10"
        notes.append(f"**[{name}](results/{name}/episodes.csv)**. Число доставок {verdict}. "
                     f"Из десяти попыток без подъёма осталось {10-g}. Средняя конечная ошибка равна {mm} мм при 7,84 мм у baseline.")
    if not notes: raise ValueError("Нет готовых вариантов награды")
    mark = "## Изменение весов награды"
    md = md.split(mark)[0].rstrip()+"\n\n"+mark+"\n\n"+"\n\n".join(notes)
    md += "\n\nПри изменении коэффициента меняется шкала суммарной награды. Поэтому полезность изменения оцениваю по доставкам и расстояниям в исходной задаче. При исходных 10/10 обнаружить улучшение SR на этих стартах невозможно. Для проверки переносимости нужны дополнительные независимые старты.\n"
    path.write_text(md,encoding="utf8",newline="\n")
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
                store(info,raw,curve_from_log(archive))
    report()
