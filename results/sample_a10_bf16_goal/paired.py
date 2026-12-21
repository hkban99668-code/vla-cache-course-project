"""Closed-loop, paired VLA-Cache evaluation. Launch under xvfb-run from VLA-Experiment."""
import argparse, contextlib, hashlib, inspect, json, os, shutil, statistics, sys, time
from pathlib import Path
from types import SimpleNamespace

root = Path(__file__).resolve().parent
base = root / "vla-cache/src/openvla"
ckpt = base / "checkpoints/openvla-7b-finetuned-libero-spatial"
os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="2",
                  TF_CPP_MIN_LOG_LEVEL="3", WANDB_MODE="disabled", MUJOCO_GL="glx",
                  LIBGL_ALWAYS_SOFTWARE="1", LIBERO_CONFIG_PATH=str(root/"libero_config"))
os.chdir(base)
sys.path.insert(0, str(base))
import torch
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")
import numpy as np
from PIL import Image
from libero.libero import benchmark
from experiments.robot import openvla_utils as api
from experiments.robot.robot_utils import set_seed_everywhere, invert_gripper_action, normalize_gripper_action
from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env, get_libero_image
from transformers.models.llama import modeling_llama
gpu = torch.cuda


def load(kind, folder):
    dtype = dict(fp16=torch.float16, bf16=torch.bfloat16)[kind]
    set_seed_everywhere(7)
    # The official loader writes config and code. Keep the verified snapshot intact.
    work = folder / ("model_" + kind)
    work.mkdir()
    for p in ckpt.iterdir():
        if p.is_file():
            dest = work / p.name
            if p.suffix == ".safetensors":
                dest.symlink_to(p.resolve())
            else:
                shutil.copy2(p, dest)
    # Resolve the base-model processor from the checked-out OpenVLA source offline.
    shutil.copy2(base / "prismatic/extern/hf/processing_prismatic.py", work)
    for name in ("preprocessor_config.json", "tokenizer_config.json"):
        cfg_path = work / name
        cfg_path.write_text(cfg_path.read_text().replace("openvla/openvla-7b--processing_prismatic.", "processing_prismatic."))
    cfg = SimpleNamespace(pretrained_checkpoint=str(work), load_in_4bit=False,
                          load_in_8bit=False, use_vla_cache=False)
    if kind == "fp16":
        for fn in (api.get_vla, api.get_vla_action):
            source = inspect.getsource(fn)
            assert source.count("torch.bfloat16") == 1
            exec(source.replace("torch.bfloat16", "torch.float16"), vars(api))
    model = api.get_vla(cfg).eval()
    gpu.synchronize()
    assert next(model.parameters()).dtype == dtype
    proc = api.get_processor(cfg)
    key = "libero_spatial"
    if key not in model.norm_stats:
        key += "_no_noops"
    assert key in model.norm_stats
    return cfg, model, proc, key


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def evaluate(args):
    assert "V100" in gpu.get_device_name()
    src = root/"transformers-cache/src/transformers/models/llama/modeling_llama.py"
    assert src.read_bytes() == Path(modeling_llama.__file__).read_bytes()
    folder = root/"results"/time.strftime("paired_"+args.dtype+"_%Y%m%d_%H%M%S")
    folder.mkdir()
    print(folder.name)
    shutil.copy2(Path(__file__).resolve(), folder)
    save(folder/"run.json", dict(args=vars(args), gpu=gpu.get_device_name(), torch=torch.__version__,
         seed=7, env_seed=0, wait=10, cap=220, repos=(root/"logs/repos.txt").read_text()))
    suite = benchmark.get_benchmark_dict()["libero_spatial"]()
    log = (folder/"model.log").open("w", buffering=1)
    with contextlib.redirect_stdout(log):
        cfg, model, proc, key = load(args.dtype, folder)
    print("READY", next(model.parameters()).dtype)
    lc = model.language_model.config
    lengths = []
    def count(module, inputs):
        if inputs[0].shape[1] > 1:
            lengths.append(inputs[0].shape[1])
    layers = model.language_model.model.layers
    for layer in layers:
        layer.register_forward_pre_hook(count)
    original = api.get_layer_mask_schedule
    entropy_mode = "original"
    def schedule(attention):
        nonlocal entropy_mode
        if entropy_mode == "original":
            result = original(attention)
            if torch.isfinite(result).all():
                return result
            print("NONFINITE schedule, retrying entropy in float32", file=sys.stderr)
            entropy_mode = "float32"
        # Keep the model precision. Promote attention means for log(0 + 1e-10).
        result = original([a.float() for a in attention[:-1]] + [attention[-1]])
        if not torch.isfinite(result).all():
            raise ValueError("nonfinite schedule")
        return result
    api.get_layer_mask_schedule = schedule

    @torch.inference_mode()
    def predict(img, prev, desc, last):
        lengths.clear()
        with contextlib.redirect_stdout(log):
            return api.get_vla_action(cfg, model, proc, cfg.pretrained_checkpoint,
                dict(full_image=img, prev_image=prev), desc, key, center_crop=True, last_caches=last)

    def reset_cache(enabled):
        cfg.use_vla_cache = enabled
        lc.reusable_patches = None
        lc.proportion_attn_var = None

    def episode(tid, state, enabled, warm):
        reset_cache(enabled)
        set_seed_everywhere(7)
        tag = f"t{tid:02d}_s{state:02d}_" + ("on" if enabled else "off")
        print("START", tag)
        env, desc = get_libero_env(suite.get_task(tid), "openvla", resolution=256)
        rows = []
        try:
            env.reset()
            obs = env.set_init_state(suite.get_task_init_states(tid)[state])
            for _ in range(10):
                obs, _, _, _ = env.step(get_libero_dummy_action("openvla"))
            first = get_libero_image(obs, 224)
            digest = hashlib.sha256(first.tobytes()).hexdigest()
            if warm:
                for mode in (False, True):
                    reset_cache(mode)
                    mem = None
                    for _ in range(3):
                        _, mem, _ = predict(first, first, desc, mem)
                    del mem
                reset_cache(enabled)
                print("WARM_OK", entropy_mode)
            prev, last = first, None
            gpu.synchronize()
            gpu.reset_peak_memory_stats()
            start = time.perf_counter()
            with (folder/(tag+".jsonl")).open("x", buffering=1) as f:
                for step in range(220):
                    img = first if step == 0 else get_libero_image(obs, 224)
                    pos = obs["robot0_eef_pos"].tolist()
                    gpu.synchronize()
                    before = time.perf_counter()
                    action, last, overlay = predict(img, prev, desc, last)
                    gpu.synchronize()
                    ms = 1000*(time.perf_counter()-before)
                    assert action.shape == (7,) and np.isfinite(action).all()
                    assert len(lengths) == len(layers), lengths
                    if step == 0:
                        full = max(lengths)
                    skip = [full-n for n in lengths]
                    assert min(skip) >= 0 and max(skip) <= 130
                    if not enabled or step == 0:
                        assert not any(skip)
                    ids = getattr(lc, "reusable_patches", None)
                    candidates = ids.numel() if ids is not None else 0
                    cmd = invert_gripper_action(normalize_gripper_action(action.copy(), binarize=True))
                    obs, _, done, _ = env.step(cmd.tolist())
                    row = dict(step=step, ms=ms, action=action.tolist(), cmd=cmd.tolist(), pos=pos,
                               candidates=candidates, skipped=skip, success=bool(done), entropy=entropy_mode)
                    f.write(json.dumps(row, allow_nan=False)+"\n")
                    rows.append(row)
                    if step in (0, 1, 30, 80, 150):
                        Image.fromarray(np.asarray(overlay)).save(folder/f"{tag}_{step}.png")
                    prev = img
                    if done:
                        break
                    if (step+1)%50 == 0:
                        print(tag, step+1, "ms", round(ms), "max_skip", max(skip))
            elapsed = time.perf_counter()-start
            times = [r["ms"] for r in rows]
            skips = [statistics.mean(r["skipped"]) for r in rows[1:]]
            active = sum(x > 0 for x in skips)
            if enabled and not active:
                raise RuntimeError("No layer reduced its sequence length")
            out = dict(tag=tag, task=desc, initial_sha=digest, success=bool(done), steps=len(rows),
                       mean_ms=statistics.mean(times), median_ms=statistics.median(times),
                       peak_mib=gpu.max_memory_allocated()/2**20, active=active,
                       avg_skip=statistics.mean(skips) if skips else 0, wall_s=elapsed, entropy=entropy_mode)
            save(folder/(tag+".json"), out)
            print(tag, int(done), len(rows), round(out["mean_ms"],2), round(out["median_ms"],2),
                  active, round(out["avg_skip"],2))
            return out
        finally:
            env.close()

    pairs = []
    for state in args.states:
        for tid in args.tasks:
            order = [False, True] if (state+tid)%2 == 0 else [True, False]
            results = {on: episode(tid, state, on, not pairs and i == 0) for i,on in enumerate(order)}
            a, b = results[False], results[True]
            assert a["initial_sha"] == b["initial_sha"]
            speed = a["mean_ms"]/b["mean_ms"]
            pairs.append(dict(off=a, on=b, speedup=speed))
            save(folder/"pairs.json", pairs)
            print("PAIRED", tid, state, round(speed,4))
    print("COMPLETE", len(pairs), folder.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", choices=["fp16","bf16"], required=True)
    p.add_argument("--tasks", type=int, nargs="+", choices=range(10), required=True)
    p.add_argument("--states", type=int, nargs="+", choices=range(50), required=True)
    evaluate(p.parse_args())
