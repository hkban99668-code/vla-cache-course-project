from pathlib import Path
import importlib.util
import numpy as np
def load():
    root=Path(__file__).resolve().parent
    spec=importlib.util.spec_from_file_location('asp_policy',root/'model/policy.py')
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.load_policy(root/'model',device='cpu')
def score(model,x):
    v=np.array(x,copy=True)
    v[:,3]=np.maximum(v[:,3],0)
    y=model.scores(v).numpy().ravel()
    assert y.shape==(16,) and np.isfinite(y).all()
    return y
