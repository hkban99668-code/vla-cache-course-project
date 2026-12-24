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
import types
# Only the standalone HF modules are required. Avoid loading the training stack.
pkg=types.ModuleType("prismatic")
pkg.__path__=[str(base/"prismatic")]
sys.modules["prismatic"]=pkg
from experiments.robot import openvla_utils as api
from experiments.robot.robot_utils import set_seed_everywhere, invert_gripper_action, normalize_gripper_action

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



torch.serialization.add_safe_globals([np.core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype('float64')),type(np.dtype('float32'))])
from libero.libero import benchmark
from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env, get_libero_image
