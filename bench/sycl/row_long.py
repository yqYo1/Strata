"""Pin the two 32769-token inputs after public chat rendering."""
import hashlib
import json
import time
import re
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
    trim,end=(11,"") if label=="summary" else (12," ...")
    content=tok.decode(text[:-trim],errors="strict")+end+question
    body=dict(model=model,messages=[dict(role="user",content=content)],temperature=0,
              max_tokens=0,reasoning_budget_tokens=262144,answer_budget_tokens=131072,
              stream=True,stream_options={"include_usage":True})
    if count:
        n=count(body)
        print("render",label,trim,n,flush=True)
        check(n==32769,"rendered size")
    payload=json.dumps(body,sort_keys=True,ensure_ascii=False).encode()
    return payload,hashlib.sha256(payload).hexdigest(),trim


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

PINS={
    "summary":("e5111593ad855616d3727ce7db37640f0af59c9cba4ce4970a8e6138bc42f035",119657),
    "ja":("3d7119313cd9be518cc28805ce463dd61a0bbf4e661a0403cd1999deb1683008",119972),
}


def stream(req,check,sample=None,*,diagnostic=None,received=None,on_error=None):
    # Measure client TTFT through the first non-empty text delta.
    started=time.monotonic()
    first=finish=usage=None
    thought=hashlib.sha256()
    answer=hashlib.sha256()
    raw_size=text_bytes=0
    with urllib.request.urlopen(req,timeout=1800) as response:
        for line in response:
            stamp=time.monotonic()
            raw_size+=len(line)
            check(raw_size<512<<20,"stream byte bound")
            if not line.strip() or line.startswith(b":"):
                continue
            check(line.startswith(b"data:"),"SSE")
            data=line[5:].strip()
            if data==b"[DONE]":
                break
            event=json.loads(data)
            if on_error is not None and "error" in event:
                on_error(event["error"])
            check("error" not in event,"server stream error")
            if event.get("usage"):
                check(usage is None,"duplicate usage")
                usage=event["usage"]
            for choice in event["choices"]:
                delta=choice.get("delta",{})
                for attr,h in (("reasoning_content",thought),("content",answer)):
                    if delta.get(attr):
                        if first is None:
                            first=stamp-started
                            if sample:
                                sample("first",stamp)
                        chunk=delta[attr].encode()
                        if sample:
                            if text_bytes<2048<=text_bytes+len(chunk):
                                sample("2KiB",stamp)
                            text_bytes+=len(chunk)
                        h.update(chunk)
                        if received is not None:
                            received[attr].extend(chunk)
                        if diagnostic is not None and attr=="reasoning_content":
                            diagnostic.extend(chunk)
                if choice.get("finish_reason"):
                    check(finish is None,"duplicate finish")
                    finish=choice["finish_reason"]
        else:
            raise RuntimeError("incomplete SSE stream")
    check(first and finish and usage,"missing stream evidence")
    empty=hashlib.sha256().digest()
    check(answer.digest()!=empty and thought.digest()!=empty,"missing answer or thought")
    return dict(ttft=first,wall=time.monotonic()-started,finish=finish,
                thought=thought.hexdigest(),answer=answer.hexdigest(),usage=usage)


def measure(api,route,check,proc,key,pid,model,task,*,qk=False,handoff=False,trace=False,
            fingerprints=None,model_id=None,prior=(),boundary=None,blocks=None,on_error=None):
    data,sha,trim=fixture(task,model,None,route,check)
    check((sha,len(data))==PINS[task],"serialized prompt drift")
    req=urllib.request.Request(f"http://127.0.0.1:{api.PORT}/v1/chat/completions",data=data,
        headers={"Content-Type":"application/json","Authorization":"Bearer "+key})
    print("start",task,sha,trim,flush=True)
    if blocks is not None:
        check(boundary is None and not handoff and not trace,"exclusive client witness")
        received={"reasoning_content":bytearray(),"content":bytearray()}
        result=stream(req,check,received=received,on_error=on_error)
        # Outside TTFT and stream timing. Keep only fixed-size fingerprints across requests.
        for name,part in (("thought","reasoning_content"),("answer","content")):
            buf=received.pop(part)
            check(hashlib.sha256(buf).hexdigest()==result[name],"client witness")
            blocks(task,name,len(buf),tuple(hashlib.sha256(buf[i:i+16]).digest() for i in range(0,len(buf),16)))
            del buf
    elif boundary is not None:
        check(not handoff and not trace, "separate resource observations")
        boundary("start",time.monotonic())
        def tick(name,stamp):
            if name=="first":
                boundary(name,stamp)
        result=stream(req,check,tick,on_error=on_error)
        boundary("done",time.monotonic())
    elif handoff:
        from mixed import host_snapshot,host_report
        marks=[]
        def sample(label, stamp):
            marks.append((label,stamp,host_snapshot(pid)))
        sample("start",time.monotonic())
        result=stream(req,check,sample,on_error=on_error)
        sample("done",time.monotonic())
        check([m[0] for m in marks]==["start","first","2KiB","done"],"missing boundary")
        for (_,start,a),(label,end,b) in zip(marks,marks[1:]):
            print("interval",label,end-start,flush=True)
            host_report(label,a,b,end-start)
    elif trace=="client":
        received=bytearray()
        result=stream(req,check,diagnostic=received,on_error=on_error)
        check(hashlib.sha256(received).hexdigest()==result["thought"],"client digest")
        # Calculate fingerprints after the response, independent of SSE framing.
        print("diagnostic blocks",len(received),"".join(
            hashlib.sha256(received[i:i+16]).hexdigest()[:16]
            for i in range(0,len(received),16)),flush=True)
    else:
        result=stream(req,check,on_error=on_error)
    print("client",json.dumps(result),flush=True)
    snap=api.metrics(key)
    row,*previous=snap["requests"]
    check([r["id"] for r in previous]==list(reversed(prior)) and row["id"] not in prior,
          "request history continuity")
    fields="prompt_tokens reused prompt_read output_tokens engine_generated prompt_ms decode_ms drafts_accepted drafts_offered finish"
    print("server",{k:row[k] for k in fields.split()},flush=True)
    u=result["usage"]
    check(list(api.cpu_seconds(proc))==[pid] and snap["totals"]["requests"]==1+len(prior),"same worker")
    check(row["prompt_tokens"]==u["prompt_tokens"]==row["reused"]+row["prompt_read"]==32769 and
          row["reused"]==u["prompt_tokens_details"]["cached_tokens"] and
          (1<=row["prompt_read"]<=64 if prior else row["reused"]==0),"prompt reuse")
    check(u["completion_tokens"]==row["output_tokens"]>=1000 and result["finish"]=="stop" and
          0<u["completion_tokens_details"]["reasoning_tokens"]<=262144,"complete generation")
    actual=(row["output_tokens"],u["completion_tokens_details"]["reasoning_tokens"],
            row["drafts_accepted"],row["drafts_offered"],result["thought"],result["answer"])
    if fingerprints is not None:
        check(model_id and fingerprints.setdefault((model_id,task),actual)==actual,
              ("repeat output or draft drift",model_id,task,actual))
    if qk:
        expected={
            "summary":(2075,60,1170,1917,
                "f615515d62155dceefcb2eee95d93155c243ddd42e209ef2d000bb28f5711b68",
                "52a9dcff5fae98d102b8d47afc7a10f2d3f36bf816caccff77f7291718e8aa1b"),
            "ja":(2246,608,1224,2002,
                "faef15ed79d364a05167f37976d95819dbcac211c4d61ee7e3cadb26de5ac140",
                "c3843f634e4f6366e342ff30b65111f821c4147d2d861de7d6197881fd92308e"),
        }
        reference=expected[task]
        if prior:
            # The last conversation can change the drafter history.
            # Freeze observations across warmed workers independently.
            check(fingerprints is not None and not trace and not handoff,"unbound warm pass")
            matches=(actual[:2]+actual[4:])==(reference[:2]+reference[4:])
        else:
            matches=actual==reference
        if trace:
            print("diagnostic reference match",matches,flush=True)
        else:
            check(matches,"PP QK output or draft drift")
    return row


def reconcile(data,row,check,*,reserve=8):
    check(reserve in (0,8),"worker reserve")
    room=1048576-reserve-32769
    limits=re.findall(rb"^ROWLIMIT (.+)$",data,re.M)
    print("limits",limits,flush=True)
    check(limits==[f"32769 1 {room} 262144 131072".encode()],"effective budgets")
    commands=re.findall(rb"^ROWGEN (.+)$",data,re.M)
    print("commands",commands,flush=True)
    check(commands==[f"GEN {room} 32769".encode()],"native limit")
    passes=re.findall(rb"^strata serve: prompt (.+)$",data,re.M)
    clocks=re.findall(rb"^ROWPROCESS (.+)$",data,re.M)
    print("native",passes,"cpu",clocks,flush=True)
    check(len(passes)==1 and len(clocks)==5,"single pass performance screen")
    check(0<=row["reused"]<32769 and row["reused"]+row["prompt_read"]==32769,"pass reuse")
    header=f'32769 tokens = {row["reused"]} reused + {row["prompt_read"]} read in '.encode()
    m=re.match(re.escape(header)+rb"(\d+) ms .*?, (\d+) generated in (\d+) ms .*?, drafts accepted (\d+) of (\d+),",passes[0])
    check(m,"native input")
    pp,n,tg,a,o=map(int,m.groups())
    check(abs(pp-row["prompt_ms"])<=1 and abs(tg-row["decode_ms"])<=1 and
          (a,o)==(row["drafts_accepted"],row["drafts_offered"]) and
          n==row["engine_generated"] and n-row["output_tokens"] in (0,1),"pass accounting")
    times=[]
    for phase,clock in zip((b"pp",b"refill",b"gap",b"tg"),clocks):
        tag,*nums=clock.split()
        check(tag==phase and len(nums)==5 and all(v.isdigit() for v in nums),"clock fields")
        times.append(int(nums[0]))
    tag,cost=clocks[4].split()
    pp_delta=sum(times[:2])/1000-pp
    tg_delta=times[3]/1000-tg
    if reserve==0:
        print("clock deltas ms",pp_delta,tg_delta,flush=True)
    check(tag==b"read_ns" and 0<int(cost)<10*min(times[0],times[3]) and
          max(abs(pp_delta),abs(tg_delta))<(10 if reserve==0 else 1),"CPU boundaries")


def decode_report(data,row,check,*,subchunk=False):
    timing,=re.findall(rb"^strata decode timing: (.+)$",data,re.M)
    exchange,=re.findall(rb"^Q4 decode exchange slots=(.+)$",data,re.M)
    kv,=re.findall(rb"^strata serve: KV streaming: (.+)$",data,re.M)
    print("decode",timing,"exchange",exchange,"request KV",kv,flush=True)
    n=row["engine_generated"]
    accepted=row["drafts_accepted"]
    offered=row["drafts_offered"]
    match=re.match(rb"(\d+) windows, avg T ([\d.]+), ([\d.]+) tokens/window, ([\d.]+) ms/window = "
                   rb"verify ([\d.]+) .*?commit/emit ([\d.]+) \+ draft ([\d.]+);",timing)
    check(match and b"OVERFLOW" not in kv,"decode intervals")
    w=int(match[1])
    width,tokens,wall,verify,commit,draft=map(float,match.groups()[1:])
    # Budget bit 2 commits a matched EOS without a bonus token. Only
    # the final window can lack its usual extra verifier token.
    matched_eos=w-(n-accepted)
    check(w>0 and 0<=accepted<=offered<=7*w and
          (matched_eos==0 or (matched_eos==1 and accepted>0 and row["finish"]=="stop")) and
          abs(width-1-offered/w)<=0.0051 and abs(tokens-n/w)<=0.0051 and
          abs(wall-row["decode_ms"]/w)<=0.0051+1/w,
          "window accounting")
    slots,*spans=exchange.split()
    check(slots.isdigit() and len(spans)==6,"exchange fields")
    clocks={}
    for label,span in zip((b"apply",b"wait",b"publish",b"upload",b"join",b"worker"),spans):
        name,values=span.split(b"=")
        count,elapsed,cpu,errors=map(int,values.split(b","))
        check(label==name and 0<=count<=w and min(elapsed,cpu)>=0 and errors==0,"exchange sample")
        clocks[name]=(count,elapsed)
    check(clocks[b"apply"][0]==w and clocks[b"worker"][0]==clocks[b"join"][0],
          "exchange coverage")
    nested=[clocks[k] for k in (b"wait",b"publish",b"upload")]
    check(len({count for count,_ in nested})==1 and
          0<nested[0][0]<=min(int(slots),clocks[b"worker"][0]) and
          sum(ns for _,ns in nested)<=clocks[b"apply"][1],"exchange nesting")
    # Wait/publish/upload nest in apply. Worker time may overlap draft.
    outer=sum(clocks[k][1] for k in (b"apply",b"join"))/1e6/w
    residual=row["decode_ms"]/w-verify-commit-draft-outer
    print("inferred matched EOS",matched_eos,flush=True)
    check(residual>=-(0.0151+1/w),"overlapping outer regions")
    print("ms/window apply+join",outer,"residual including rounding",residual,flush=True)
    if not subchunk:
        return
    check(w==906 and matched_eos==1 and residual<=0.05,"summary decode coverage")
    m=re.search(rb"GPU-reach wait ([\d.]+) \+ per-layer host ([\d.]+) "
                rb"\[plan [\d.]+ actq [\d.]+ jobs [\d.]+ CPU ([\d.]+)\] \+ stage ([\d.]+)\)",timing)
    check(m,"subchunk verify counters")
    reach,host,cpu,stage=map(float,m.groups())
    check(0<cpu<=host and reach>0 and stage>=0,"subchunk host nesting")
    check(reach+host+stage<=verify+0.0201,"subchunk verify nesting")
    print("verify remainder ms/window",verify-reach-host-stage,flush=True)


def reach_report(data,row,check):
    """Validate every layer against the verifier's independent window counters."""
    check(re.findall(rb"^ROWREACH_END (.*)$",data,re.M)==[b"0"],"reach clock error")
    (windows,wait,host),=re.findall(
        rb"^strata decode timing: (\d+) windows, .*?GPU-reach wait ([\d.]+) "
        rb"\+ per-layer host ([\d.]+) ",data,re.M)
    windows=int(windows)
    cells={}
    for line in re.findall(rb"^ROWREACH (.*)$",data,re.M):
        t,l,count,wall,cpu,served,slow,worst=map(int,line.split())
        check(1<=t<=8 and 0<=l<40 and 0<count<=windows and (t,l) not in cells and
              0<=slow<=count and 0<worst<=wall<=count*worst and
              0<cpu<=wall+10000*count and served>0,"reach cell")
        cells[t,l]=(count,wall,cpu,served,slow,worst)
    widths={t:c[0] for (t,l),c in cells.items() if l==0}
    check(len(cells)==40*len(widths) and sum(widths.values())==windows==906 and
          sum((t-1)*n for t,n in widths.items())==row["drafts_offered"],"widths")
    totals=[]
    for l in range(40):
        entries=[cells[t,l] for t in widths]
        check([x[0] for x in entries]==list(widths.values()),"layer counts")
        totals.append([sum(x[k] for x in entries) for k in range(1,6)])
    for k,expected in ((0,wait),(2,host)):
        check(abs(sum(x[k] for x in totals)/1e6/windows-float(expected))<=0.0051,
              "window time reconciliation")
    print("reach widths",widths,flush=True)
    for t in widths:
        print("reach rows",t,[cells[t,l][1:] for l in range(40)],flush=True)
