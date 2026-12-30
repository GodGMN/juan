"""Fresh natural training cases and auxiliary arithmetic facts for the second pilot."""
import json
from pathlib import Path
import random
import re
import pyarrow as pa
from calibrate_joint import normalize


def build():
    rng = random.Random(706)
    blocked = set()
    for path in ["bench/eval_ood_811.json","target/cal-final/calibration.json","target/v6pilot/cases.json"]:
        for r in json.loads(Path(path).read_text()):
            blocked.update(map(normalize,[r["context"],r["question"]]))
            if r["task"]=="xnli-validation":
                blocked.add(normalize(r["question"].partition(": ")[2]))
    for path in ["train_v5_chat","large-Jb4D"]:
        for line in Path("target/joint",path+".jsonl").read_text().splitlines():
            prompt=json.loads(line)["messages"][-2]["content"]
            for part in prompt.split("\n\n"):
                blocked.add(normalize(part.partition(": ")[2].split("\n")[0]))
    rows=[]
    for es,folder,file in [(True,"facebook___xnli/es","xnli-train"),(False,"google___boolq","boolq-train")]:
        p, = (Path.home()/".cache/huggingface/datasets"/folder).rglob(file+".arrow")
        data = pa.ipc.open_stream(str(p)).read_all()
        count=0
        for i in rng.sample(range(len(data)),len(data)):
            r = data.slice(i,1).to_pylist()[0]
            ctx = r["premise"] if es else r["passage"]
            question = r["hypothesis"] if es else r["question"]
            if normalize(ctx) in blocked or normalize(question) in blocked or len(ctx)>1500 or len(question.encode())>850:
                continue
            blocked.update(map(normalize,[ctx,question]))
            q = "¿Se deduce necesariamente del texto que: "+question+"?" if es else question.rstrip("?")+"?"
            gold = ["SI","?","NO"][r["label"]] if es else ("YES" if r["answer"] else "NO")
            rows.append(dict(id=f"mixed-{file}-{i}",task="train-"+file,type="bool_abstain" if es else "bool",
                             lang="es" if es else "en",context=ctx,question=q,expected=gold))
            count += 1
            if count == 280:
                break
    for row in json.loads(Path("target/v6pilot/cases.json").read_text()):
        if not row["task"] in ("train-capacity","train-time"):
            continue
        _,task,i,j=row["id"].split("-")
        if int(i)>=15 or int(j)>=2:
            continue
        es=row["lang"]=="es"
        nums=list(map(int,re.findall(r"(?<!\w)\d+",row["context"])))
        n,m=nums[:2]
        yes=rng.choice([True,False])
        value=n+m+(0 if yes else rng.choice([-1,1]))
        if task=="capacity":
            q=f"¿Viajan {value} personas en total?" if es else f"Are there {value} passengers in total?"
        else:
            q=f"¿El evento terminó el día {value}?" if es else f"Did the event finish on day {value}?"
        rows.append(dict(row,id="aux-"+row["id"],task="train-aux",question=q,expected=("SI" if es else "YES") if yes else "NO"))
    assert len(rows)==len({r["id"] for r in rows})==620
    rng.shuffle(rows)
    return rows


if __name__=="__main__":
    print(json.dumps(build(),ensure_ascii=False))
