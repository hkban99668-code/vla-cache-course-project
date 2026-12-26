"""Stage a frozen evaluation in a separate workspace. Does not start a GPU job."""
from pathlib import Path
import concurrent.futures, hashlib, json, subprocess, urllib.request, time
ROOT=Path(__file__).resolve().parent
BASE=Path('/workspace/VLA-Experiment')
REF='80d195f3a30b354cadb4bb1f8d803a7b4cc9b533'
URL='https://raw.githubusercontent.com/hkban99668-code/vla-cache-course-project/'+REF+'/results/round5-final100/'
OUT=ROOT/'round2/a10-v5-final100'
SRC={
    "paired.py": "3ea63654c5ea54e39733de0fa02cae9458103080",
    "round2/candidate/context_impl.py": "1e8d6b318737dcd9a1ec851bf3a543d7b68a59d1",
    "round2/candidate/context_rank7.json": "85248cd58d8865feb1c7fda67a81879ee41660b4",
    "round2/candidate/context_rank7.pt": "858c69d7dd34602a7863593d748ad32f67f6b907",
    "round2/candidate/policy.py": "c0e212dec1b46a574162a1b1de3d4a6352300bce",
    "round2/candidate/scorer.py": "1ef0937a7a0dda6432b06f96de6fef3da83d0660",
    "round2/v5/analyze.py": "69e653fa1c0be82cbbcafc0ca5a1f9f691038646",
    "round2/v5/freeze64.npz": "7be7e8f95dabe9c21987ed1dabb0a9f52b3cb957",
    "round2/v5/plan.py": "d74e5b759ad7b4aef15e1f04cf43c08911792ff9",
    "round2/v5/rank5.py": "6a7997b850f87274efd6f3facfb582ba7dea3254"
}
WEIGHTS=[
'094ba8d798d0e13152230897e893d4d12ca3fe11ddb218f27545b1e6e7536134',
'086780bb21b61eee9fb54acc0b938017c599e9d741bcdda18da23c4617fa36d7',
'd696e042cf49abd0b5846e73cbd4931d75a5467ae44857bf8e54a90ed6588308',
'234f92229d4055749c17e904e4d3f1c9a9af3eb13f96f14eaaa4530c0c376473']
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def stage(item):
    path,name,expected=item
    if path.exists():
        data=path.read_bytes()
    else:
        for n in range(4):
            try:
                with urllib.request.urlopen(URL+name,timeout=25) as response:
                    data=response.read()
                break
            except OSError:
                if n==3:raise
                time.sleep(1+n)
    blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
    assert blob==expected, (name,blob)
    if not path.exists():
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as f:f.write(data)
def main():
    assert ROOT==Path('/workspace/A10-V5-80d195f') and __debug__
    (ROOT/'logs').mkdir(exist_ok=True)
    OUT.mkdir(parents=True,exist_ok=True)
    files=[(ROOT/k,'source/'+k,v) for k,v in SRC.items()]
    files.extend([(OUT/'comparison_meta.json','meta.json','8402db3bcc8171c05fa60f0cd5d1592d2680ca17'),
                  (OUT/'history.json','history.json','e2fe973a3257d2a060ebcd7a98d0568a01c758be')])
    with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(stage,files))
    meta=json.loads((OUT/'comparison_meta.json').read_text())
    hist=json.loads((OUT/'history.json').read_text())
    assert set(hist)=={f't{t:02}_s{s:02}' for t in range(10) for s in range(40,50)}
    print('REFERENCE_OK',len(hist))
    repos=''
    for name,old,local in [('vla-cache','vla-cache','vla-cache'),('LIBERO spatial','LIBERO','spatial-lib'),('transformers-cache','transformers-cache','fork')]:
        path=BASE/old
        actual=subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
        assert not subprocess.check_output(['git','-C',str(path),'status','--porcelain','-uno']),old
        repos+=name+' '+actual+'\n'
        if not (ROOT/local).exists():(ROOT/local).symlink_to(path,target_is_directory=True)
        assert (ROOT/local).resolve()==path.resolve()
    print(repos)
    assert repos==meta['repos'], 'repo mismatch'
    (ROOT/'logs/repos.txt').write_text(repos)
    config=ROOT/'libero_config'
    if not config.exists():config.symlink_to(BASE/'libero_config',target_is_directory=True)
    assert config.resolve()==(BASE/'libero_config').resolve()
    source=ROOT/'vla-cache/src/openvla'
    ckpt=source/'checkpoints/openvla-7b-finetuned-libero-spatial'
    for k,p in [('loader',ROOT/'paired.py'),('api',source/'experiments/robot/openvla_utils.py'),
                ('llama',ROOT/'fork/src/transformers/models/llama/modeling_llama.py'),
                ('config',ckpt/'config.json'),('model_sha',ROOT/'round2/candidate/context_rank7.pt'),
                ('adapter_sha',ROOT/'round2/v5/freeze64.npz'),('budget_sha',ROOT/'round2/v5/plan.py')]:
        assert sha(p)==meta[k],(k,sha(p))
    for name,size in meta['weights'].items():
        assert (ckpt/name).stat().st_size==size,name
    expected={f'model-0000{i+1}-of-00004.safetensors':v for i,v in enumerate(WEIGHTS)}
    assert set(expected)==set(meta['weights'])
    for name,h in expected.items():
        digest=hashlib.sha256()
        with (ckpt/name).open('rb') as f:
            for chunk in iter(lambda:f.read(8388608),b''):digest.update(chunk)
        assert digest.hexdigest()==h,name
        print('WEIGHT_OK',name,h[:16])
    assert sha(OUT/'evaluate_a10.py')=='2f8249b7b42ef0ffaa6fb3edb9d3bf7a2eb3a3cce77d34be0d4192962a3c1bde'
    print('PREP_OK')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    main()
