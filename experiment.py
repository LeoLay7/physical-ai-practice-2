"""Run one controlled PandaPickCube experiment using the course implementation."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REV = "70ea0fe0e039846126bd0f87f38738b710a0d515"
PLANS = {
    "baseline": (1001, {}),
    "max_iters_500": (500, {}),
    "box_target_strong": (1001, {"box_target": 40.0}),
    "qpos_strong": (1001, {"robot_target_qpos": 30.0}),
    "short_250": (250, {}),
}


def source():
    folder = Path("course_src").resolve()
    if not folder.exists():
        subprocess.run(["git", "clone", "https://git@git.sourcecraft.dev/practicum/ap-physicalai-1.git",
                        str(folder)], check=True)
        subprocess.run(["git", "-C", str(folder), "checkout", "--detach", REV], check=True)
    actual = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True)
    if actual.strip() != REV:
        raise ValueError("Unexpected course revision")
    return folder


def train(folder, name, steps, weights):
    text = (folder / "train.py").read_text(encoding="utf-8")
    marker = "    raw_env = registry.load(ENV_NAME, config=env_cfg)"
    if text.count(marker) != 1:
        raise ValueError("Unexpected environment setup")
    changes = [f"    env_cfg.reward_config.scales.{key} = {value}" for key, value in weights.items()]
    script = folder / ("run_" + name + ".py")
    script.write_text(text.replace(marker, "\n".join(changes + [marker])), encoding="utf-8")
    cmd = [sys.executable, str(script), "--num_envs", "4096", "--max_iters", str(steps),
           "--seed", "1", "--exp_name", name, "--device", "cuda:0"]
    timing = Path("logs") / name / "seconds.txt"
    script.write_text(script.read_text(encoding="utf-8").replace(
        "    elapsed = time.time() - t_start",
        f"    elapsed = time.time() - t_start\n    with open({str(timing)!r}, 'w') as f: f.write(str(elapsed))"
    ), encoding="utf-8")
    subprocess.run(cmd, check=True)
    return float(timing.read_text())


def evaluate(folder, log, out, steps):
    sys.path.insert(0, str(folder))
    import inference as sim
    import imageio.v2 as video
    import torch
    import jax
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    checkpoint = log / f"model_{steps - 1}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    events = EventAccumulator(str(log), size_guidance={"scalars": 0}).Reload()
    tag = next(t for t in events.Tags()["scalars"] if t.lower() in {"training/mean_reward", "train/mean_reward"})
    history = events.Scalars(tag)
    point = history[-1]
    with (out / "reward.csv").open("w", newline="") as handle:
        table = csv.writer(handle)
        table.writerow(["step", "mean_reward"])
        table.writerows((p.step, p.value) for p in history)
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 3.6), layout="constrained")
    ax = fig.subplots()
    ax.plot([p.step for p in history], [p.value for p in history], color="#006574")
    ax.set(title=out.name, xlabel="Iteration", ylabel=tag)
    ax.grid(alpha=.2)
    fig.savefig(out / "reward.png", dpi=150)
    if not 0 <= steps - 1 - point.step < 10:
        raise ValueError(f"Unexpected last step {point.step}")
    runner = sim.build_runner(str(checkpoint), "cuda:0")
    policy = runner.get_inference_policy(device="cuda:0")
    cfg = sim.registry.get_default_config(sim.ENV_NAME)
    env = sim.registry.load(sim.ENV_NAME, config=cfg)
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    rows = []
    with video.get_writer(str(out / "preview.mp4"), fps=0.5 / env.dt, codec="libx264") as writer:
        for seed in range(42, 52):
            torch.manual_seed(seed)
            traj, reward, grip, ok, dist = sim.rollout_single_episode(
                env, policy, jax.random.PRNGKey(seed), cfg.episode_length,
                isinstance(env.observation_size, dict), reset, step)
            rows.append(dict(seed=seed, reward=float(reward), grasp=int(grip),
                             success=int(ok), distance_m=float(dist)))
            for frame in env.render(traj[::2], height=480, width=640):
                writer.append_data(frame)
            del traj
    with (out / "episodes.csv").open("w", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=rows[0].keys())
        table.writeheader()
        table.writerows(rows)
    print(rows, flush=True)
    return dict(metric_step=point.step, mean_reward=point.value, successes=sum(r["success"] for r in rows),
                grasps=sum(r["grasp"] for r in rows), episodes=len(rows))


def run(name, existing=None):
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    steps, weights = PLANS[name]
    folder = source()
    out = Path("results") / name
    out.mkdir(parents=True, exist_ok=True)
    log = Path(existing) if existing else Path("logs") / name
    if not existing and log.exists():
        raise FileExistsError(f"Refusing to overwrite {log}")
    if existing:
        clock = log / "seconds.txt"
        seconds = float(clock.read_text()) if clock.is_file() else None
    else:
        seconds = train(folder, name, steps, weights)
    (out / "settings.json").write_text(json.dumps(dict(
        revision=REV, experiment=name, training_seed=1, envs=4096, steps=steps,
        weights=weights, seconds=seconds, evaluation_seeds=list(range(42, 52))), indent=2))
    info = dict(name=name, iterations=steps, weights=weights, wall_seconds=seconds)
    info.update(evaluate(folder, log, out, steps))
    print(info)
    (out / "summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    import zipfile
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as pack:
        for path in out.iterdir():
            if path.is_file():
                pack.write(path, path.name)
        for path in log.rglob("*"):
            if path.is_file() and (path.suffix in (".pt", ".json", ".txt") or "tfevents" in path.name):
                pack.write(path, Path("logs") / name / path.relative_to(log))
    return str(archive.resolve())


if __name__ == "__main__":
    run(*sys.argv[1:])
