import difflib, json, re, sys, unicodedata
import numpy as np
truth = json.load(open(sys.argv[1]))
def n(w): return re.sub(r"[^\w]", "", unicodedata.normalize("NFC", w.lower()))
rows = {}
for p in sys.argv[2:]:
    d = json.load(open(p))
    hy = [(n(w["w"]), w) for w in d["words"] if n(w["w"])]
    gt = [(n(w["w"]), w) for w in truth]
    sm = difflib.SequenceMatcher(None, [a for a, _ in gt], [a for a, _ in hy], autojunk=False)
    es, ee, matched = [], [], 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                g, h = gt[i1 + k][1], hy[j1 + k][1]
                es.append(abs(h["start"] - g["start"])); ee.append(abs(h["end"] - g["end"])); matched += 1
    es, ee = np.array(es), np.array(ee)
    rows[f"{d['engine']}:{d['model']}"] = {"words_truth": len(gt), "matched": matched, "start_err_ms_median": round(float(np.median(es)) * 1000), "start_err_ms_p90": round(float(np.percentile(es, 90)) * 1000),
        "end_err_ms_median": round(float(np.median(ee)) * 1000), "end_err_ms_p90": round(float(np.percentile(ee, 90)) * 1000), "within_100ms_start_%": round(float((es < 0.1).mean() * 100)), "seconds": d["seconds"]}
print(json.dumps(rows, indent=1))
