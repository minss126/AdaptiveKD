import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from decimal import Decimal, ROUND_HALF_UP
import fcntl
import json
import math
from pathlib import Path
import pickle
import statistics
import subprocess
import sys

from data_layout import locate

ROOT = Path(__file__).resolve().parent
DATASETS = ("cifar10", "cifar100", "tinyimagenet", "imagenet100_64")
ALGORITHMS = ("fedavg", "fedprox", "moon", "scaffold", "fedlc", "fedgkd")
SECTIONS = ("table1", "table2", "table3", "table5", "table6", "table7", "figure1")
MODES = ("plain", "fixed01", "fixed03", "adaptive")
SWEEP = ("fixed0", "fixed0.01", "fixed0.03", "fixed0.05", "fixed01", "fixed03", "fixed0.5", "fixed1", "fixed3")
PARTITIONS = ("iid", "beta_0.1")
ABLATION = ("adaptive", "adaptive_l2", "rprime_only", "db_only", "fixed1")
LABELS = {
    "plain": "Plain", "fixed01": "Fixed 0.1", "fixed03": "Fixed 0.3", "adaptive": "Adaptive",
    "adaptive_l2": "JS → normalized L2",
    "rprime_only": "w/o discrepancy (r′)", "db_only": "w/o reliability (d_b)", "fixed1": "Fixed (λ=1)",
    "byot": "BYOT baseline", "byot+": "BYOT + Adaptive",
    "fedacl_local": "FedACL local baseline", "fedacl_local+": "FedACL local + Adaptive",
    "cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "tinyimagenet": "TinyImageNet",
    "imagenet100_64": "ImageNet100-64", "iid": "IID", "beta_0.3": "β=0.3", "beta_0.1": "β=0.1",
}

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def q(value, digits):
    return Decimal(str(value)).quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)

def requested_sections(name):
    return SECTIONS if name == "all" else (name,)

def cells_for(manifest, sections):
    return [c for c in manifest["cells"]
            if c["section"] in sections or (c["section"] == "table5" and "table2" in sections)]

def trial_cli(recipe, data, output, run, device):
    return recipe["flags"] + ["--device", device, "--datadir", str(data),
                              "--logdir", str(output), "--log_file_name", run]

def check_settings(actual, expected):
    return sorted(k for k, value in expected.items() if actual.get(k) != value)

def read_result(file, recipe):

    with file.open("rb") as f:
        doc = pickle.load(f)
    mismatch = check_settings(doc["args"], recipe["settings"])
    acc = doc["acc_global"]
    if mismatch or len(acc) != recipe["settings"]["round"] or not all(math.isfinite(x) and 0 <= x <= 100 for x in acc):
        raise ValueError(f"Invalid completed run {file.name}: mismatched settings {mismatch}, accuracy length {len(acc)}")
    return doc

def lambda_from_run(doc):
    branch = doc["byot_branch_need_client_stats"]
    stats = doc["byot_effective_alpha_client_stats"]
    result = {"rounds": doc["byot_effective_alpha_mean"], "last_client_rounds": []}
    if not len(result["rounds"]) == len(branch) == len(stats) == len(doc["acc_global"]):
        raise ValueError("Incomplete adaptive-weight series")
    for b, r in zip(branch[-30:], stats[-30:]):
        if not b or b.keys() != r.keys():
            raise ValueError("Missing branch-level weights")
        row = []
        for cid in sorted(b, key=int):
            weights = [b[cid][f"effective_lambda_B{i}"] for i in (1, 2, 3)]
            if not all(math.isfinite(w) and 0 <= w <= 1 for w in weights):
                raise ValueError("Invalid branch weight")
            if abs(statistics.mean(weights) - r[cid]["mean"]) > 1e-7:
                raise ValueError("Branch weights disagree with the logged client weight")
            row.append([int(cid), *weights])
        result["last_client_rounds"].append(row)
    return result

def organize(cells, values):
    groups = defaultdict(dict)
    for c in cells:
        key = tuple(c[k] for k in ("section", "model", "dataset", "algorithm", "partition", "method"))
        groups[key][c["seed"]] = values[c["run"]]
    expected = {"table1": {0}, "table3": {0,1,2}, "table5": {0,1,2}, "table6": {0}, "table7": {0}, "figure1": {0}}
    return {k: (statistics.mean(g.values()), statistics.pstdev(g.values()))
            for k, g in groups.items() if g.keys() == expected[k[0]]}

def table_outputs(sections, g, output, method=None):
    output.mkdir(parents=True, exist_ok=True)

    def raw(section, model, ds, alg, part, mode):
        return g[(section, model, ds, alg, part, mode)]

    regular_cols = [(ds, p) for ds in DATASETS for p in PARTITIONS]
    ext_cols = [(ds, p) for ds in DATASETS[2:] for p in PARTITIONS]

    def emit(section, headings, rows):
        names = [row[0] for row in rows]
        cols = list(zip(*(row[1] for row in rows)))
        with (output / f"{section}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("Method", *headings))
            writer.writerows((n, *v) for n, v in zip(names, zip(*cols)))
        parts = ["| Method | " + " | ".join(headings) + " |",
                 "| --- | " + " | ".join("---:" for _ in headings) + " |"]
        parts += ["| " + " | ".join((n, *v)) + " |" for n, v in zip(names,zip(*cols))]
        (output / f"{section}.md").write_text("\n".join(parts) + "\n", encoding="utf-8")

    def header(cols):
        return [f"{LABELS[d]} {LABELS[p]}" for d,p in cols]

    for sec in sections:
        if sec == "figure1":
            continue
        if sec == "table1":

            emit(sec, ("0", "0.01", "0.03", "0.05", "0.1", "0.3", "0.5", "1", "3"), [
                (LABELS[p], [str(q(raw(sec,"resnet18","cifar100","fedavg",p,m)[0],3)) for m in SWEEP])
                for p in ("iid","beta_0.3","beta_0.1")])
        elif sec == "table2":
            view = []
            full = []
            for m in MODES[1:]:
                pvals, vals = [], []
                for ds,p in regular_cols:
                    pairs = [(raw("table5","resnet18",ds,a,p,m)[0],
                              raw("table5","resnet18",ds,a,p,"plain")[0]) for a in ALGORITHMS]
                    pvals.append(f"{q(statistics.mean(q(a,2)-q(b,2) for a,b in pairs),2):+.2f}")
                    vals.append(f"{statistics.mean(a-b for a,b in pairs):+.8f}")
                view.append((LABELS[m],pvals))
                full.append((LABELS[m],vals))
            emit(sec,header(regular_cols),view)
            emit("table2_unrounded",header(regular_cols),full)
        elif sec == "table3":
            variants = (method,) if method else ABLATION
            emit(sec,header(regular_cols),[(LABELS[m], [
                str(q(raw(sec,"resnet18",ds,"fedavg",p,m)[0],2)) for ds,p in regular_cols])
                for m in variants])
        elif sec == "table5":
            view = []
            for a in ALGORITHMS:
                for m in MODES:
                    scores = []
                    for ds,p in regular_cols:
                        v,std = raw(sec,"resnet18",ds,a,p,m)
                        shown = q(q(v,2),1) if ds.startswith("cifar") else q(v,2)
                        scores.append(f"{shown} ± {q(std,2)}")
                    view.append((f"{a.upper()} / {LABELS[m]}",scores))
            emit(sec,header(regular_cols),view)
        elif sec == "table6":
            for model in ("resnet34","resnet50"):
                emit(f"{sec}_{model}",header(ext_cols),[(LABELS[m], [
                    str(q(raw(sec,model,ds,"fedavg",p,m)[0],2)) for ds,p in ext_cols])
                    for m in ("plain","fixed03","adaptive")])
        elif sec == "table7":
            emit(sec,header(ext_cols),[(LABELS[m], [
                str(q(q(raw(sec,"resnet18",ds,"fedavg",p,m)[0],3),2)) for ds,p in ext_cols])
                for m in ("byot","byot+","fedacl_local","fedacl_local+")])

    with (output / "accuracy_cells.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("section","model","dataset","algorithm","partition","method","mean","population_std"))
        writer.writerows((*k,*v) for k,v in sorted(g.items()) if k[0] != "figure1")

def figure_output(cells, lambdas, output):
    import numpy as np
    from figure import PAPER_DATASETS, plot_effective_lambda_per_dataset

    rounds, clientwise, branchwise = (defaultdict(dict) for _ in range(3))
    plotted = []
    for c in cells:
        if c["section"] != "figure1":
            continue
        ds, p = c["dataset"], c["partition"]
        data = lambdas[c["run"]]
        rounds[ds][p] = np.asarray(data["rounds"])
        by_client = defaultdict(list)
        for frame in data["last_client_rounds"]:
            for client, *weights in frame:
                by_client[client].append(weights)
        clients = np.asarray([np.mean(by_client[cid], axis=0) for cid in sorted(by_client)])
        clientwise[ds][p] = clients.mean(axis=1)
        branchwise[ds][p] = clients.mean(axis=0)
        plotted.append((ds,p,len(clients),clients.mean(),*branchwise[ds][p]))
    plot_effective_lambda_per_dataset(rounds,clientwise,branchwise,output,
                                     smooth_windows={d.key:d.smooth for d in PAPER_DATASETS})
    with (output / "figure1_last30.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(("dataset","partition","n_clients_observed","mean","B1","B2","B3"))
        w.writerows(plotted)

def report(args, manifest, sections):
    cells = cells_for(manifest, sections)
    if args.method:
        cells = [c for c in cells if c["method"] == args.method]
    ids = {c["run"] for c in cells}
    lam_ids = {c["run"] for c in cells if c["section"] == "figure1"}
    if args.reference:
        scores = read_json(ROOT / "reference/accuracy.json")
        if lam_ids:
            lambdas = read_json(ROOT / "reference/lambda.json")
    else:
        missing = sorted(name for name in ids if not (args.results / f"{name}.pkl").is_file())
        if missing:
            raise SystemExit(f"{len(missing)} runs not found in {args.results}; first: {', '.join(missing[:5])}")
        scores, lambdas = {}, {}
        for name in sorted(ids):
            d = read_result(args.results / f"{name}.pkl", manifest["runs"][name])
            scores[name] = d["acc_global"][-30:]
            if name in lam_ids:
                lambdas[name] = lambda_from_run(d)
    if any(len(scores[name]) != 30 for name in ids):
        raise ValueError("A run is missing final-window observations")
    values = {name: statistics.mean(scores[name]) for name in ids}
    table_outputs(sections,organize(cells,values),args.output,args.method)
    if lam_ids:
        figure_output(cells,lambdas,args.output)

def run_jobs(args, jobs, manifest):
    from main import get_args
    for name in jobs:
        recipe = manifest["runs"][name]
        parsed = vars(get_args(trial_cli(recipe, args.data_root, args.results,name,"cpu")))
        mismatch = check_settings(parsed,recipe["settings"])
        if mismatch:
            raise ValueError(f"{name}: flags no longer match frozen settings: {mismatch}")
    if args.action == "check" and not args.check_data:
        print(f"{len(jobs)} recipes passed parser/configuration validation")
        return
    data = {
        ds: locate(ds,args.data_root,args.tiny_data,args.imagenet_data,
                   content=args.verify_pixels)
        for ds in sorted({manifest["runs"][n]["settings"]["dataset"] for n in jobs})
    }
    if args.action == "check":
        print(f"{len(jobs)} recipes passed; datasets validated: {', '.join(data)}")
        return
    import torch
    gpus = args.gpus.split(",")
    if len(set(gpus)) != len(gpus) or any(not g.isdecimal() or int(g) >= torch.cuda.device_count() for g in gpus):
        raise ValueError("Pass distinct visible CUDA indices, e.g. --gpus 0,1 (no GPU available if CUDA is not detected)")
    args.results.mkdir(parents=True, exist_ok=True)
    if args.match_gpu:
        names = [torch.cuda.get_device_name(int(g)) for g in gpus]
        missing = {manifest["runs"][n]["historical_gpu"] for n in jobs} - set(names)
        if missing:
            raise ValueError(f"These historical device types are not visible: {', '.join(sorted(missing))}")
    todo = [[] for _ in gpus]
    loads = [0.0] * len(gpus)
    for name in sorted(jobs,key=lambda n: (-manifest["runs"][n]["historical_minutes"],n)):
        recipe = manifest["runs"][name]
        candidates = [i for i,g in enumerate(gpus) if not args.match_gpu or
                      torch.cuda.get_device_name(int(g)) == recipe["historical_gpu"]]
        lane = min(candidates,key=lambda i:loads[i])
        loads[lane] += recipe["historical_minutes"]
        todo[lane].append(name)

    def lane(work):
        gpu, queue = work
        failures = []
        for name in queue:
            recipe = manifest["runs"][name]
            out = args.results / f"{name}.pkl"
            try:
                with (args.results / f".{name}.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if out.exists():
                        read_result(out,recipe)
                        print(f"skip complete {name}",flush=True)
                        continue
                    print(f"GPU {gpu}: {name}",flush=True)
                    log = args.results / f"{name}.terminal.log"
                    with log.open("a",encoding="utf-8") as f:
                        subprocess.run([sys.executable,"-u",str(ROOT/"main.py"),
                                        *trial_cli(recipe,data[recipe["settings"]["dataset"]],
                                                   args.results,name,f"cuda:{gpu}")],
                                       cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
                    read_result(out,recipe)
            except (OSError,ValueError,KeyError,TypeError,EOFError,pickle.UnpicklingError,subprocess.CalledProcessError) as exc:
                print(f"FAILED {name}: {exc}",file=sys.stderr,flush=True)
                failures.append(name)
        return failures

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        failures = [name for lane_failures in pool.map(lane, zip(gpus,todo)) for name in lane_failures]
    if failures:
        raise SystemExit(f"{len(failures)} runs incomplete; inspect the corresponding terminal logs")

def main():
    p = argparse.ArgumentParser(description="Run experiments or regenerate paper results.")
    p.add_argument("action",choices=("list","check","run","report"))
    p.add_argument("section",choices=(*SECTIONS,"all"))
    p.add_argument("--dataset",choices=DATASETS)
    p.add_argument("--seed",type=int,choices=range(3))
    p.add_argument("--run-id",help="Restrict to a run ID printed by list")
    p.add_argument("--method",choices=ABLATION,help="Restrict Table 3 to one ablation variant")
    p.add_argument("--show-config",action="store_true",help="Print selected launch recipes as JSON with list")
    p.add_argument("--historical-gpu",help="Restrict to recipes originally run on this GPU model")
    p.add_argument("--shard",default="0/1",help="Zero-based shard, e.g. 1/4")
    p.add_argument("--gpus",default="0",help="Comma-separated visible GPU indices")
    p.add_argument("--match-gpu",action="store_true",help="Require the historical GPU model for each selected recipe")
    p.add_argument("--results",type=Path,default=Path("results/runs"))
    p.add_argument("--output",type=Path,default=Path("results/paper"))
    p.add_argument("--reference",action="store_true",help="Report from anonymized reference traces, without training")
    p.add_argument("--data-root",type=Path,default=Path("data"))
    p.add_argument("--tiny-data",type=Path)
    p.add_argument("--imagenet-data",type=Path)
    p.add_argument("--check-data",action="store_true",help="Include dataset validation in check")
    p.add_argument("--verify-pixels",action="store_true",help="Also hash all decoded pixels in folder datasets")
    a = p.parse_args()
    if a.method and a.section != "table3":
        p.error("--method is only supported with table3")
    for k in ("results","output","data_root","tiny_data","imagenet_data"):
        if getattr(a,k) is not None:
            setattr(a,k,getattr(a,k).resolve())
    manifest = read_json(ROOT / "recipes.json")
    sections = requested_sections(a.section)
    if a.action == "report":
        if a.dataset or a.seed is not None or a.run_id or a.shard != "0/1" or a.historical_gpu:
            p.error("report requires all rows of the selected section")
        report(a,manifest,sections)
        return
    if a.reference:
        p.error("--reference is only for report")
    try:
        shard, total = map(int,a.shard.split("/"))
        if not 0 <= shard < total:
            raise ValueError
    except ValueError:
        p.error("--shard must be a zero-based index/total, e.g. 0/4")
    jobs = sorted({
        c["run"] for c in cells_for(manifest,sections)
        if (not a.dataset or c["dataset"] == a.dataset)
        and (a.seed is None or c["seed"] == a.seed)
        and (not a.run_id or c["run"] == a.run_id)
        and (not a.method or c["method"] == a.method)
        and (not a.historical_gpu or manifest["runs"][c["run"]]["historical_gpu"] == a.historical_gpu)
    })[shard::total]
    if not jobs:
        p.error("No runs match the selection")
    if a.action == "list":
        if a.show_config:
            print(json.dumps({name:manifest["runs"][name] for name in jobs},indent=2))
            return
        for name in jobs:
            recipe = manifest["runs"][name]
            print(f"{name}\t{recipe['historical_gpu']}\t{recipe['historical_minutes']:.1f} min")
        return
    run_jobs(a,jobs,manifest)

if __name__ == "__main__":
    main()
