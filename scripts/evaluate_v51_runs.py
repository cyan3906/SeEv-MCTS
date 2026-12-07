import json, math, re
from collections import Counter, defaultdict
from pathlib import Path
from math_verify import parse, verify
from prompt_methods.mctsv8.utils_call import select_explicit_answer_vote

ROOT=Path("/home/jncsnlp4/SSD2/ZJJ/VReST/newoutput/mctsv8_vpw_v5_1_rollout2")
SPECS=[
 ("GSM8KHARD_seed42_n300","/home/jncsnlp4/SSD2/ZJJ/rStar/data/GSM8KHARD/test_seed42_n300.json","gsm"),
 ("math500_level4","/home/jncsnlp4/SSD2/ZJJ/VReST/data/MATH/math500_level4.json","math"),
 ("AIME2026","/home/jncsnlp4/SSD2/ZJJ/VReST/data/AIME2026/test_all.json","aime"),
]

def prediction(x):
    r=x.get("response")
    if r and r!="Failed to generate response!":
        return str(r),"response"
    a=((x.get("decision") or {}).get("memory") or {}).get("max_vote_terminal",{}).get("sub_answers",[])
    if a:
        v=select_explicit_answer_vote(a)
        return str(v.get("response") or a[0]),"decision_recovered"
    return "","missing"

def number(s):
    a=re.findall(r"(?<![\\d.])-?\\d[\\d,]*(?:\\.\\d+)?(?![\\d.])",s or "")
    return float(a[-1].replace(",","")) if a else None

def latex_equal(g,t):
    try:
        a=parse("$"+str(g).strip("$")+"$")
        b=parse("$"+str(t).strip("$")+"$")
        if a and b and verify(a,b,timeout_seconds=5):
            return True
    except Exception:
        pass
    a,b=number(str(g)),number(str(t))
    return a is not None and b is not None and math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-6)

for name,input_path,kind in SPECS:
    src={str(x["id"]):x for x in json.load(open(input_path,encoding="utf-8"))}
    gp=ROOT/name/"generation.json"
    data=json.load(open(gp,encoding="utf-8"))
    good=failed=recovered=0
    statuses=Counter()
    cats=defaultdict(lambda:[0,0])
    details={}
    for iid,x in data.items():
        p,ps=prediction(x)
        if ps.startswith("decision"): recovered+=1
        if kind=="gsm":
            gold=src[str(iid)]["solution"]; ok=number(p) is not None and math.isclose(float(gold),number(p),rel_tol=1e-9,abs_tol=1e-6); cat="GSM8KHARD"
        elif kind=="aime":
            gold=src[str(iid)]["extra_info"]["answer"]; ok=number(p) is not None and math.isclose(float(gold),number(p),rel_tol=1e-9,abs_tol=1e-6); cat="AIME2026"
        else:
            gold=src[str(iid)]["extra_info"]["answer"]; ok=latex_equal(gold,p); cat=src[str(iid)]["extra_info"].get("subject","Unknown")
        status=x.get("answer_extract_status","missing")
        if not p: failed+=1; status="failed"
        elif ps.startswith("decision") and status!="ok": status="recovered_from_decision"
        statuses[status]+=1; cats[cat][1]+=1
        if ok: good+=1; cats[cat][0]+=1
        details[str(iid)]={"correct":bool(ok),"prediction":p,"gold":str(gold),"status":status,"time_seconds":x.get("time")}
    total=len(data)
    result={"source_file":str(gp),"dataset":name,"method":"mctsv8_vpw_v5_1_rollout2","total":total,"completed":total-failed,"failed":failed,"correct":good,"incorrect":total-good,"accuracy":good/total if total else 0,"accuracy_percent":round(100*good/total,2) if total else 0,"response_coverage":(total-failed)/total if total else 0,"recovered_from_decision":recovered,"answer_extract_status_counts":dict(statuses),"by_category":{k:{"correct":v[0],"total":v[1],"accuracy_percent":round(100*v[0]/v[1],2)} for k,v in sorted(cats.items())},"details":details}
    (ROOT/name/"accuracy.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(name,json.dumps({k:result[k] for k in ["total","correct","accuracy_percent","failed","recovered_from_decision","by_category"]},ensure_ascii=False))
