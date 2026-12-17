import json, re, sys
MAP = {'θ':'theta','′':"'",'√':'sqrt','°':'deg','π':'pi','∠':'ang','≈':'~','×':'*','·':'*','≤':'<=','≥':'>=','−':'-','→':'->','△':'tri','∥':'||','⊥':'perp','α':'alpha','β':'beta','φ':'phi','ω':'omega','Δ':'Delta','²':'^2','³':'^3'}
def clean(s):
    s = s or ''
    s = re.sub(r'\n*\[Type [ABC]\]\s*$', '', s.strip())
    for k, v in MAP.items(): s = s.replace(k, v)
    s = s.replace('\n', ' ')
    return s.encode('ascii', 'backslashreplace').decode('ascii')
pid = int(sys.argv[1]); qmax = int(sys.argv[2]) if len(sys.argv) > 2 else 150; amax = int(sys.argv[3]) if len(sys.argv) > 3 else 260
for l in open('analysis/reverse_verify/sample.jsonl', encoding='utf-8'):
    n = json.loads(l)
    if n['pid'] != pid: continue
    print(f"[{n['uid']}] d{n['depth']}{' T' if n['is_terminal'] else ''} r1={n['r1']:.1f}")
    print(f"   Q: {clean(n['sub_question'])[:qmax]}")
    print(f"   A: {clean(n['sub_answer'])[-amax:] if len(clean(n['sub_answer']))>amax else clean(n['sub_answer'])}")
