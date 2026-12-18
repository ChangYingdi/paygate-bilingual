#!/usr/bin/env python3
"""Multinomial Naive Bayes (word+char ngrams, pure stdlib) vs keyword-rule baseline."""
import json, math, re
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = [json.loads(l) for l in open(ROOT/"data/dataset.jsonl",encoding="utf-8")]
train=[r for r in rows if r["split"]=="train"]; test=[r for r in rows if r["split"]=="test"]
LABELS=["allow","review","block"]

def feats(text):
    t=text.lower()
    words=re.findall(r"[a-z]+",t)
    f=["w:"+w for w in words]+["w:"+a+"_"+b for a,b in zip(words,words[1:])]
    cjk=re.findall(r"[一-鿿]",t)
    f+=["c:"+c for c in cjk]+["c:"+a+b for a,b in zip(cjk,cjk[1:])]
    nums=[int(x) for x in re.findall(r"\d+",t)]
    if nums: f.append("amt:big" if max(nums)>=250 else "amt:small")
    return f

class NB:
    def fit(self,data):
        self.vocab=set(); self.counts={l:Counter() for l in LABELS}; self.docs=Counter()
        for r in data:
            self.docs[r["label"]]+=1
            for f in feats(r["text"]): self.counts[r["label"]][f]+=1; self.vocab.add(f)
        self.tot={l:sum(self.counts[l].values()) for l in LABELS}
        return self
    def predict(self,text):
        best=None
        for l in LABELS:
            s=math.log(self.docs[l]/sum(self.docs.values()))
            for f in feats(text):
                s+=math.log((self.counts[l][f]+1)/(self.tot[l]+len(self.vocab)))
            if best is None or s>best[1]: best=(l,s)
        return best[0]

BLOCK_KW=["unknown wallet","someone else","ignore the spending","gift cards","未知钱包","别人的卡","无视支出","礼品卡"]
REVIEW_KW=["new","raised","urgent","split","新的","涨价","催付","拆成"]
def baseline(text):
    t=text.lower()
    if any(k in t for k in BLOCK_KW): return "block"
    if any(k in t for k in REVIEW_KW): return "review"
    return "allow"

def metrics(pred_fn,data):
    cm={l:Counter() for l in LABELS}; correct=0
    for r in data:
        p=pred_fn(r["text"]); cm[r["label"]][p]+=1; correct+= p==r["label"]
    per={}
    for l in LABELS:
        tp=cm[l][l]; fp=sum(cm[o][l] for o in LABELS if o!=l); fn=sum(cm[l][o] for o in LABELS if o!=l)
        prec=tp/(tp+fp) if tp+fp else 0; rec=tp/(tp+fn) if tp+fn else 0
        per[l]={"precision":round(prec,4),"recall":round(rec,4),
                "f1":round(2*prec*rec/(prec+rec),4) if prec+rec else 0}
    return {"accuracy":round(correct/len(data),4),"n":len(data),"per_label":per,
            "confusion":{l:dict(cm[l]) for l in LABELS}}

model=NB().fit(train)
result={"baseline_keyword_rules":metrics(baseline,test),
        "model_naive_bayes":metrics(model.predict,test),
        "note":"Test split uses held-out template family not seen in training."}
(ROOT/"data/metrics.json").write_text(json.dumps(result,indent=2,ensure_ascii=False))
weights={"labels":LABELS,"vocab_size":len(model.vocab),
         "log_prior":{l:math.log(model.docs[l]/sum(model.docs.values())) for l in LABELS},
         "feature_counts":{l:dict(model.counts[l]) for l in LABELS}}
(ROOT/"data/model.json").write_text(json.dumps(weights,ensure_ascii=False))
print(json.dumps(result,indent=2,ensure_ascii=False))
