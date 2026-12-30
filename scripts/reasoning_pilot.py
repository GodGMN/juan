"""Generate disjoint reasoning triples and independent language controls for Juan."""
import json
from pathlib import Path
import random

import pyarrow as pa
from calibrate_joint import normalize


def triple(rng, task, test, es):
    a,b,c,d = [f"R{x}" for x in rng.sample(range(100,10000),4)]
    n,m = rng.sample(range(10,95),2)
    if task == "order":
        if test:
            phrase = "{} weighs more than {}." if not es else "{} pesa más que {}."
            q = f"¿Es {c} más ligero que {a}?" if es else f"Is {c} lighter than {a}?"
        else:
            phrase = "{} llegó antes que {}." if es else "{} arrived before {}."
            q = f"¿Llegó {a} antes que {c}?" if es else f"Did {a} arrive before {c}?"
        contexts = []
        for edges in [[(a,b),(b,c)],[(b,a),(c,b)],[(a,b),(c,b)]]:
            rng.shuffle(edges)
            contexts.append(" ".join(phrase.format(*e) for e in edges))
    elif task == "capacity":
        k = n+m+rng.choice([-2,-1,0,1,2])
        if test:
            q = f"¿Puede pagar {a} los dos artículos sin endeudarse?" if es else f"Can {a} afford both items without borrowing?"
            template = (f"Los precios son {n} y {m} euros. El saldo disponible de {a} es " if es else
                        f"The prices are {n} and {m} euros. The available balance of {a} is ")
            unit = " euros."
        else:
            q = "¿Hay asiento para todos?" if es else "Is there a seat for everyone?"
            template = (f"Viajan {n} adultos y {m} niños. El autobús {a} tiene " if es else
                        f"There are {n} adults and {m} children. Bus {a} has ")
            unit = " asientos de pasajeros." if es else " passenger seats."
        contexts = [template+str(v)+unit for v in [max(n+m,k),min(n+m-1,k)]]
        contexts.append(template+("desconocido." if es and test else "un número desconocido"+unit if es else "unknown." if test else "an unknown number of"+unit))
    elif task == "rule":
        if test:
            q = f"¿Recibirá {a} el premio?" if es else f"Will {a} receive the prize?"
            rule = ("Reciben el premio todos y solo los equipos que ganan ambas rondas." if es else
                    "All and only teams winning both rounds get the prize.")
            fact = f"{a} ganó la primera ronda." if es else f"{a} won round one."
            variants = [f"{a} ganó la segunda.",f"{a} perdió la segunda.",f"{d} ganó la segunda."] if es else [
                f"{a} won round two.",f"{a} lost round two.",f"{d} won round two."]
        else:
            q = f"¿Se admite a {a}?" if es else f"Is {a} admitted?"
            rule = "Se admite a quien tiene pase y reserva, y solo a quien cumple ambas condiciones." if es else "Admission requires a pass and a booking. These two conditions suffice."
            fact = f"{a} tiene pase." if es else f"{a} has a pass."
            variants = [f"{a} tiene reserva.",f"{a} no tiene reserva.",f"{d} tiene reserva."] if es else [
                f"{a} has a booking.",f"{a} has no booking.",f"{d} has a booking."]
        contexts = [f"{rule} {fact} {v}" for v in variants]
    else:
        q = (f"¿Terminó {a} antes del día {n+m}?" if es else f"Did {a} finish before day {n+m}?")
        if test:
            q = f"¿Caduca {a} antes del día {n+m}?" if es else f"Does {a} expire before day {n+m}?"
        action = ("caduca" if test else "terminó") if es else ("expires" if test else "finished")
        contexts = []
        for who, duration in [(a,m-1),(a,m+rng.randrange(2)),(d,m-1)]:
            contexts.append((f"{a} comenzó el día {n}. {who} {action} {duration} días después del día {n}." if es else
                             f"{a} started on day {n}. {who} {action} {duration} days after day {n}."))
    return q, contexts


def build():
    rng = random.Random(705)
    rows = []
    for split,size in [("train",36),("test",20)]:
        for task in ("order","capacity","rule","time"):
            for i in range(size):
                es = i%2==0
                q, contexts = triple(rng,task,split=="test",es)
                for j,ctx in enumerate(contexts):
                    rows.append(dict(id=f"{split}-{task}-{i}-{j}",task=split+"-"+task,type="bool_abstain",
                                     lang="es" if es else "en",context=ctx,question=q,expected=["SI" if es else "YES","NO","?"][j]))
    blocked = set()
    for path in ["bench/eval_ood_811.json","target/cal-final/calibration.json"]:
        for r in json.loads(Path(path).read_text()):
            blocked.update(map(normalize,[r["context"],r["question"]]))
    for path in ["train_v5_chat","large-Jb4D"]:
        for line in Path("target/joint",path+".jsonl").read_text().splitlines():
            blocked.add(normalize(json.loads(line)["messages"][-2]["content"].split("\n\n")[0].partition(": ")[2]))
    for es,folder,file in [(True,"facebook___xnli/es","xnli-validation"),(False,"google___boolq","boolq-train")]:
        p, = (Path.home()/".cache/huggingface/datasets"/folder).rglob(file+".arrow")
        data = pa.ipc.open_stream(str(p)).read_all()
        count = 0
        for i in rng.sample(range(len(data)),len(data)):
            r = data.slice(i,1).to_pylist()[0]
            ctx = r["premise"] if es else r["passage"]
            q = "¿Se deduce necesariamente del texto que: "+r["hypothesis"]+"?" if es else r["question"].rstrip("?")+"?"
            if normalize(ctx) in blocked or normalize(q) in blocked or len(ctx)>1500 or len(q.encode())>950:
                continue
            blocked.update(map(normalize,[ctx,q]))
            gold = ["SI","?","NO"][r["label"]] if es else ("YES" if r["answer"] else "NO")
            rows.append(dict(id=f"{file}-{i}",task=file,type="bool_abstain" if es else "bool",
                             lang="es" if es else "en",context=ctx,question=q,expected=gold))
            count += 1
            if count == 120:
                break
    assert len(rows)==len(set((r["context"],r["question"]) for r in rows))==912
    rng.shuffle(rows)
    return rows


if __name__=="__main__":
    print(json.dumps(build(),ensure_ascii=False))
