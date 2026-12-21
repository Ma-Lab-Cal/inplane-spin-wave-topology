"""Modal launcher for the in-plane FDFD work (scripts/ipopt). Outputs on the volume `magnon-fdopt` under /ipopt/<tag>/.

    modal run --detach scripts/ipopt/modal_ip.py::job --script lead_scan.py --tag scanA --args out.json --env "K=V;K2=V2"
    modal run --detach scripts/ipopt/modal_ip.py::campaign --device bend --tag run1 --env "N1=180;..."
"""
import os
import sys

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
GPU = os.environ.get("IPOPT_GPU", "A100-80GB")

NM_ENV = {"NM_BACKEND": "torch", "NM_DEVICE": "cuda", "NM_DTYPE": "float64", "MKL_THREADING_LAYER": "GNU",
          "MKL_SERVICE_FORCE_INTEL": "1", "OMP_NUM_THREADS": "1", "NM_TORCH_COMPILE": "False",
          "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1"}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libxrender1", "libglib2.0-0", "libgomp1")
    .pip_install("torch==2.11.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("neuralmag==1.0.0", "torchdiffeq==0.2.5", "sympy==1.14.0", "scipy", "numpy", "pyvista", "tqdm", "matplotlib")
    .env(NM_ENV)
    .add_local_dir(os.path.join(ROOT, "nmag"), "/root/repo/nmag", ignore=["__pycache__"])
    .add_local_dir(os.path.join(ROOT, "scripts/fdopt"), "/root/repo/scripts/fdopt", ignore=["__pycache__", "*.html", "*.md"])
    .add_local_dir(HERE, "/root/repo/scripts/ipopt", ignore=["__pycache__", "*.html", "*.md"])
)
vol = modal.Volume.from_name("magnon-fdopt", create_if_missing=True)
app = modal.App("magnon-ipopt")


class _Tee:
    def __init__(self, path, stream):
        self.f = open(path, "a", buffering=1)
        self.s = stream

    def write(self, x):
        self.s.write(x)
        self.f.write(x)

    def flush(self):
        self.s.flush()
        self.f.flush()


def _parse(env):
    return dict(kv.split("=", 1) for kv in env.split(";") if kv)


@app.function(image=image, gpu=GPU, timeout=24 * 3600, volumes={"/vol": vol}, memory=32768,
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def run_script(script: str, tag: str, args: list, env: dict):
    """python scripts/ipopt/<script> <args...> with cwd = /vol/ipopt/<tag> (relative output paths land on the volume)."""
    import subprocess
    import threading
    import time
    os.environ.update({k: str(v) for k, v in env.items()})
    out = f"/vol/ipopt/{tag}"
    os.makedirs(out, exist_ok=True)
    stop = threading.Event()

    def committer():
        while not stop.wait(120):
            try:
                vol.commit()
            except Exception:
                pass
    th = threading.Thread(target=committer, daemon=True)
    th.start()
    with open(os.path.join(out, f"{os.path.splitext(script)[0]}.log"), "a") as lf:
        p = subprocess.run([sys.executable, f"/root/repo/scripts/ipopt/{script}", *args], cwd=out, stdout=lf,
                           stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": "/root/repo"})
    stop.set()
    vol.commit()
    return f"rc {p.returncode}"


@app.local_entrypoint()
def job(script: str, tag: str, args: str = "", env: str = ""):
    e = _parse(env)
    print(f"[modal_ip] {script} tag={tag} args={args} env={e} gpu={GPU}", flush=True)
    print(run_script.remote(script, tag, args.split(), e), flush=True)
    print("done", flush=True)


@app.function(image=image, gpu=GPU, timeout=24 * 3600, volumes={"/vol": vol}, memory=65536,
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def campaign_fn(device: str, tag: str, env: dict):
    os.environ.update({k: str(v) for k, v in env.items()})
    os.chdir("/root/repo")
    sys.path.insert(0, "/root/repo"); sys.path.insert(0, "/root/repo/scripts/ipopt"); sys.path.insert(0, "/root/repo/scripts/fdopt")
    out = f"/vol/ipopt/{tag}/{device}"
    os.makedirs(out, exist_ok=True)
    sys.stdout = _Tee(os.path.join(out, "run.log"), sys.stdout)
    if device.startswith("fan"):                      # 1:3 cross junction W -> N / E / S (scripts/ipopt/ipfan.py)
        import ipfan as mod
    elif device.startswith("warc"):                   # arc-seeded bends of radius R (scripts/ipopt/arc_opt.py)
        import arc_opt as mod
    elif device.startswith("aseed"):                  # seed-arc radius sweep, no optimization (scripts/ipopt/arc_seed_sweep.py)
        import arc_seed_sweep as mod
    else:
        import ipbend as mod
    Cp = mod.Campaign(device, out)
    Cp.commit_cb = vol.commit
    Cp.run()
    vol.commit()
    return "done"


@app.local_entrypoint()
def campaign(device: str, tag: str = "run1", env: str = ""):
    e = _parse(env)
    print(f"[modal_ip] campaign {device} tag={tag} env={e} gpu={GPU}", flush=True)
    print(campaign_fn.remote(device, tag, e), flush=True)
    print("done", flush=True)
