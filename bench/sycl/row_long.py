"""Pin the two 32769-token inputs after public chat rendering."""
import hashlib
import json
import urllib.request


def fixture(label, model, count, route, check):
    from placement import regular
    wire, tok = regular(True)
    if label=="summary":
        wire=route.request()
        sha="28c36909aa72d1221232be2e7a1e528f077760432937eaa93b97410e3985b16d"
    else:
        check(label=="ja","workload")
        sha="885007b15ef04db56edf2119347a2395c8e3ffff94b251e82667cfa6c9aef256"
    check(hashlib.sha256(wire).hexdigest()==sha,"legacy input")
    ids=list(map(int,wire.splitlines()[0].split()[-1].split(b",")))
    left=tok.encode("<|im_start|>user\n",parse_special=True)
    right=tok.encode("\n<|im_end|>\n<|im_start|>assistant\n<think>\n",parse_special=True)
    check(ids[:len(left)]==left and ids[-len(right):]==right,"legacy template")
    # Account for the public Qwen4 effort header. Adjust only the end
    # of the excerpt, preserving the question and code introduction.
    source=tok.decode(ids[len(left):-len(right)],errors="strict")
    question=""
    if label=="ja":
        source,sep,suffix=source.rpartition("\n抜粋はここまでです。")
        check(sep,"Japanese task")
        question=sep+suffix
    text=tok.encode(source)
    cut=len(text)
    seen=set()
    space=0
    for _ in range(24):
        check(len(text)-96<=cut<=len(text),"template drift")
        if (cut,space) in seen:
            space+=1
            check(space<=4,"no stable excerpt boundary")
        seen.add((cut,space))
        try:
            content=tok.decode(text[:cut],errors="strict")+" "*space+question
        except UnicodeDecodeError:
            cut-=1
            continue
        body=dict(model=model,messages=[dict(role="user",content=content)],temperature=0,
                  max_tokens=0,reasoning_budget_tokens=262144,answer_budget_tokens=131072,
                  stream=True,stream_options={"include_usage":True})
        n=count(body)
        print("render",label,len(text)-cut,space,n,flush=True)
        if n==32769:
            payload=json.dumps(body,sort_keys=True,ensure_ascii=False).encode()
            return payload,hashlib.sha256(payload).hexdigest(),len(text)-cut
        cut+=32769-n
    raise RuntimeError("unreachable prompt size")


def pin(api,route,check,proc,key,pid,model):
    def count(body):
        req=urllib.request.Request(
            f"http://127.0.0.1:{api.PORT}/v1/chat/completions/count_tokens",
            data=json.dumps(body).encode(),
            headers={"Content-Type":"application/json","Authorization":"Bearer "+key})
        with urllib.request.urlopen(req,timeout=90) as response:
            return json.load(response)["input_tokens"]

    for task in ("summary","ja"):
        data,sha,trim=fixture(task,model,count,route,check)
        check(count(json.loads(data))==32769,"render count")
        print("fixture",task,sha,trim,len(data),flush=True)
    check(list(api.cpu_seconds(proc))==[pid] and api.metrics(key)["totals"]["requests"]==0,
          "unexpected generation during token count")
