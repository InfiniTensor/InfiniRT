"""Run from the isolated checkout used by run_frameworks.sh. Each sample starts a new process."""
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path.cwd()
HERE = Path(__file__).resolve().parent
SITE = Path(os.environ["LM_SITE"])
PY = os.environ["LM_PYTHON"]
MODEL = os.environ["QWEN_MODEL"]
CUDA = Path(os.environ["CUDA_HOME"])
NCCL = Path(os.environ["NCCL_HOME"])
N = 8  # Prespecified. t(.95, 7) = 1.894579.
OUT = ROOT / "evidence"
OUT.mkdir(exist_ok=True)

def sample(case, group, index, item):
    name = f"{item}-{index}-{group}"
    orig = group == "A"
    version = "orig" if group != "C" else "rebuilt"
    it = "A" if group != "C" else "rebuilt"
    binary = "A" if group != "C" else "C"
    python = PY if case in ("eager", "graph") else sys.executable
    env = dict(HOME=os.environ["HOME"], PATH="/usr/local/bin:/usr/bin:/bin",
               OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               LANG="C.UTF-8", CUDA_VISIBLE_DEVICES="0")
    if case in ("eager", "graph"):
        rt = SITE/"infinilm/_lib" if orig else ROOT/"final/lib"
        env["PYTHONPATH"] = str(SITE)
        env["EXPECT_RT"] = str(rt/"libinfinirt.so")
        paths = [rt]
        command = [PY,"-B",str(HERE/"qwen.py"),MODEL,case]
    else:
        rt = ROOT/(f"rt-{case}/lib" if orig else "final/lib")
        paths = [rt]
        if case == "lm":
            paths += [ROOT/f"lm-{version}/build/linux/x86_64/release",ROOT/f"lm-{version}/lib"]
        elif case == "it":
            paths += [ROOT/f"it-{it}",ROOT/"ops-it/lib"]
        command = [str(ROOT/f"{case}-{binary}-bench"),"100000"]
    env["LD_LIBRARY_PATH"] = ":".join(map(str,paths+[CUDA/"lib64",NCCL/"lib"]))
    with (OUT/f"{name}.log").open("w") as log:
        def run(cmd):
            p = subprocess.run(cmd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
            print(p.stdout,file=log,flush=True)
            p.check_returncode()
            return p.stdout
        run([python,"-ISB",str(ROOT/"check_env.py")])
        if case in ("it","lm"):
            deps=run(["ldd",command[0]])
            if str(rt/"libinfinirt.so") not in deps or deps.count("libinfinirt.so =>")!=1:
                raise RuntimeError(deps)
            audit=run([command[0],"0"])
            if "16 changing-input replays passed" not in audit:
                raise RuntimeError("replay audit missing")
        result=run(command)
    for line in result.splitlines():
        if line.startswith("JSON "):
            return json.loads(line[5:])
        if line.startswith("RESULT "):
            _,us,cold,warm,used=line.split()
            return dict(path=str(rt/"libinfinirt.so"),us=float(us),load=float(cold)/1e6,
                        warm=float(warm)/1e6,used=int(used))
    raise RuntimeError(name)

def compare(case,candidate):
    rows=[]
    reference=None
    for i in range(N):
        order=["A",candidate] if i%2==0 else [candidate,"A"]
        row={g:sample(case,g,i+1,f"{case}-{candidate}") for g in order}
        if "tokens" in row["A"]:
            reference=reference or row["A"]["tokens"]
            if not all(row[g]["tokens"]==reference for g in order):
                raise RuntimeError("token mismatch")
        row["ratio"]=row["A"]["us"]/row[candidate]["us"]
        rows.append(row)
        print(case,candidate,i+1,row["ratio"],flush=True)
    sample_ratios=[r["ratio"] for r in rows]
    mean=statistics.mean(sample_ratios)
    sd=statistics.stdev(sample_ratios)
    lower=mean-1.894579*sd/math.sqrt(N)
    summary=dict(case=case,candidate=candidate,mean=mean,sd=sd,lower95=lower,
                 qualified=mean>=1 and lower>=.99,rounds=rows)
    (OUT/f"{case}-{candidate}.json").write_text(json.dumps(summary,indent=2)+"\n")

for item in sys.argv[1:]:
    compare(*item.split("-"))
