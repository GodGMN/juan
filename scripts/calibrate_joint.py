"""Fit an opt-in Juan joint calibration profile using disjoint cached Arrow examples."""
import argparse
import json
from pathlib import Path
import random
import re

PROBE = 4.0
PROFILE = {"model": "juan-qwen4-v5", "tag": "juan_joint_probe", "best_temperature": PROBE}


def normalize(text):
    return re.sub(r"[^\w]+", "", text.casefold())


def build(cache, training, benchmark, out):
    import pyarrow as pa
    rng = random.Random(179)
    excluded = set()
    for item in json.loads(benchmark.read_text()):
        excluded.add(normalize(item["context"] or item["question"]))
        if item["type"].startswith("bool"):
            excluded.add(normalize(item["question"]))
    for path in training:
        for line in path.read_text().splitlines():
            prompt = json.loads(line)["messages"][-2]["content"]
            for part in re.split(r"\n\n(?=Question: |Pregunta: )", prompt):
                excluded.add(normalize(re.split(r"\n(?:Options|Opciones):", part, 1)[0].partition(": ")[2]))
    rows = []
    for source, file, kind in [
        ("google___boolq", "boolq-train", "bool"),
        ("facebook___xnli/es", "xnli-validation", "bool_abstain"),
        ("fancyzhx___ag_news", "ag_news-train", "choice"),
        ("tau___commonsense_qa", "commonsense_qa-validation", "choice_abstain"),
    ]:
        path, = (cache/source).rglob(file+".arrow")
        data = pa.ipc.open_stream(str(path)).read_all()
        count = 0
        for index in rng.sample(range(len(data)), len(data)):
            r = data.slice(index, 1).to_pylist()[0]
            options = {}
            if kind == "bool":
                ctx, q = r["passage"], r["question"].rstrip("?")+"?"
                gold = "YES" if r["answer"] else "NO"
            elif kind == "bool_abstain":
                ctx, q = r["premise"], "¿Se deduce necesariamente del texto que: "+r["hypothesis"]+"?"
                gold = ["SI", "?", "NO"][r["label"]]
            elif kind == "choice":
                ctx, q = r["text"], "Which news category best matches this article?"
                order = rng.sample(range(4), 4)
                options = {k: ["World", "Sports", "Business", "Science & Technology"][j]
                           for k,j in zip("ABCD", order)}
                gold = "ABCD"[order.index(r["label"])]
            else:
                ctx, q = "", r["question"]
                # Omit a uniformly random option, independently of the correct answer.
                labels = rng.sample(range(5), 4)
                options = {k:r["choices"]["text"][j] for k,j in zip("ABCD", labels)}
                target = r["choices"]["label"].index(r["answerKey"])
                gold = "ABCD"[labels.index(target)] if target in labels else "?"
            key = normalize(ctx or q)
            if (not key or key in excluded or (kind != "choice" and normalize(q) in excluded)
                    or len(ctx)>1500 or len(q.encode())>950 or any(len(v.encode())>240 for v in options.values())):
                continue
            excluded.add(key)
            rows.append(dict(id=f"{file}-{index}", task=kind, type=kind, context=ctx, question=q,
                             lang="es" if kind=="bool_abstain" else "en", criteria=options, expected=gold))
            count += 1
            if count == 300:
                break
        if count != 300:
            raise ValueError(f"Too few rows for {kind}")
    rng.shuffle(rows)
    out.mkdir(exist_ok=True)
    (out/"calibration.json").write_text(json.dumps(rows,ensure_ascii=False))
    (out/"probe.json").write_text(json.dumps(PROFILE))


def fit_family(rows, base, abstain):
    import numpy as np
    from scipy.optimize import minimize
    from scipy.special import log_softmax

    labels = sorted(rows[0]["result"]["probs"])
    if ("?" in labels) != abstain or any(sorted(r["result"]["probs"]) != labels for r in rows):
        raise ValueError("Mixed label sets")
    # The API rounds probabilities to four decimals. A warm probe reduces saturation.
    logits = PROBE*np.log(np.maximum(0.00005, [[r["result"]["probs"][k] for k in labels] for r in rows]))
    gold = np.array([labels.index(r["expected"]) for r in rows])
    unknown = np.array([k=="?" for k in labels])
    def nll(params, idx):
        temp, bias = params
        scores = log_softmax(logits[idx]/temp + bias*unknown, axis=1)
        return -scores[np.arange(len(idx)),gold[idx]].mean()
    def solve(idx, bias):
        def loss(p):
            return nll(p,idx) + (np.log(p[0]/base)**2 + 2*p[1]**2)/len(idx)
        result = minimize(loss, (base,0.), method="L-BFGS-B",
                          bounds=[(.4, 5.),(-2.,2.) if bias else (0.,0.)])
        if not result.success:
            raise RuntimeError(result.message)
        return result.x
    ids = np.arange(len(rows))
    options = {"default":nll((base,0.),ids)}
    for use_bias in ([False,True] if abstain else [False]):
        scores = [nll(solve(ids[ids%5 != i],use_bias),ids[ids%5 == i]) for i in range(5)]
        options["bias" if use_bias else "temp"] = float(np.mean(scores))
    mode = min(options,key=options.get)
    temp,bias = (base,0.) if mode=="default" else solve(ids,mode=="bias")
    return round(float(temp),6),round(float(bias),6),options


def fit(source, predictions, dest):
    items = json.loads(source.read_text())
    rows = [json.loads(line) for line in predictions.read_text().splitlines()]
    if len(items)!=1200 or len(rows)!=len(items) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Incomplete probe")
    for item,row in zip(items,rows):
        expected = item["expected"]
        if expected == "YES" and "SI" in row["result"]["probs"]:
            expected = "SI"
        if expected != row["expected"] or any(item[k]!=row[k] for k in ("id","task")):
            raise ValueError("Mismatched probe")
    profile = {"model":PROFILE["model"],"tag":"juan_final_cuda_cal1","temperature_by_family":{}}
    for kind,base in [("bool",1.2),("bool_abstain",1.55),("choice",1.04),("choice_abstain",1.04)]:
        subset = [r for r in rows if r["task"]==kind]
        if len(subset)!=300:
            raise ValueError(f"Bad sample count for {kind}")
        t,b,cv = fit_family(subset,base,kind.endswith("_abstain"))
        print(kind,t,b,cv)
        profile["temperature_by_family"]["binary" if kind=="bool" else kind] = t
        if kind.endswith("_abstain"):
            profile[kind+"_bias"] = b
    dest.write_text(json.dumps(profile,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare","fit"])
    p.add_argument("directory",type=Path)
    p.add_argument("--cache",type=Path,default=Path.home()/".cache/huggingface/datasets")
    p.add_argument("--training",type=Path,nargs="+")
    p.add_argument("--benchmark",type=Path,default=Path("bench/eval_ood_811.json"))
    args = p.parse_args()
    d = args.directory
    if args.action=="prepare":
        if not args.training:
            p.error("Supply all training files with --training")
        build(args.cache,args.training,args.benchmark,d)
    else:
        fit(d/"calibration.json",d/"probe.jsonl",d/"profile.json")
