"""Exercise the ordinary row-v1 worker across cache loans and STOP. No timing gate."""
import array
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import row_context as context
from row_context import LOCK, ROOT, SOURCE, check, digest, git, route

ARENA = os.environ.get("STRATA_ROW_SERVICE_ARENA")
DET = os.environ.get("STRATA_ROW_STATE_DET")
DENSE = os.environ.get("STRATA_ROW_STATE_DENSE")
REPLAY_WIDTH = os.environ.get("STRATA_ROW_REPLAY_WIDTH")
TC = os.environ.get("STRATA_ROW_TC_DIR")
TC_REV = "c9225c204716d326537d8368efab8a0d4dd76d9a"
TC_PRODUCTS = {"generate.cpp": [1022798, "7dda44e1a4bee6d0bb780fef06c7e34958e95d1bcd53a0c96f76d3a70f8cc571"], "generate.o": [2396848, "d94de7aac33b2f6230b2391f76babf1f1daa75d14ed22c7b64332f730199f374"], "prefill.cpp": [510439, "bdb48aab59e145fea0a9b9b4b7f8ddd7fc0862ce7374f1838ec88d7a17def447"], "prefill.o": [1427352, "48f3a54efde2f89b10f8846b7df1e0cd906babbbc6463a1194ed3e41ea3b7f80"], "strata": [167437664, "e8e6975b1be87e177c8ba0e333594692e4ef657819d60b5ec945888123fe8254"]}
QK = os.environ.get("STRATA_ROW_QK_TEST")
BCS = os.environ.get("STRATA_ROW_BCS_DIR")
QSA = os.environ.get("STRATA_ROW_QSA_ARM")
QSA_DIR = os.environ.get("STRATA_ROW_QSA_DIR")
QSA_REV = "c6fb0e654c4763884baae5dcbe32a041c0790627"
QSA_PRODUCTS = {"qsa_prompt_attn_esimd.dp.cpp":[50941,"8da2777d44f64fba3996a608643559f80c13687f1445b77b9ef117fd502f0315"],"qsa_prompt_attn_esimd.dp.o":[815600,"4b16c38a9a856dc3b1a43dac08aac10b03e0532f8b221b449f46cde92bb8a8b6"],"strata":[168438144,"cf73cb031c486dcec3a11d9032ab6b71823fb8fe158fbbc7b9e30760cb3b9639"]}
TAIL = os.environ.get("STRATA_ROW_TAIL_DIR")
TAIL_MODE = os.environ.get("STRATA_ROW_TG_TAIL")
GRAPH_MEMORY = os.environ.get("STRATA_ROW_GRAPH_MEMORY")
SHORT_SPLIT = os.environ.get("STRATA_ROW_SHORT_SPLIT")
SHORT_ROUTES = os.environ.get("STRATA_ROW_SHORT_ROUTES")
HC_BANK = os.environ.get("STRATA_ROW_HC_BANK")
HC_UP = os.environ.get("STRATA_ROW_HC_UP")
HC_DOWN = os.environ.get("STRATA_ROW_HC_DOWN")
HC_EARLY = os.environ.get("STRATA_ROW_HC_PP_EARLY")
HC_INTERVAL = os.environ.get("STRATA_ROW_HC_INTERVAL")
TG_SELECT = os.environ.get("STRATA_ROW_TG_SELECT")
TAIL_REV = "da7aea55d5a7ae4feb72e75bbdb2715720c5f419"
TAIL_PRODUCTS = {"expert_source.cpp":[193118,"7a01a1f86c270dc105d832945e3656181fe39c3b2dcb650b9562afc348f0c3c3"],"expert_source.o":[477888,"cf238c6c12ebfc1e9916f3a27792b8ddf290de5ed0bb1c84287cf3fc7bf3deef"],"fused_gr.dp.cpp":[228323,"d5f724457a643ab99c16d2e38041a7400a2c426a87630677f023d4db67e001e9"],"fused_gr.dp.o":[3256112,"6e479fb6e3d9b7a547590d1dca1689835cd43f16cfd7b3690f82a1cbc18343eb"],"generate.cpp":[1032029,"12ca5bc11d1cf9d288f19f1261f97df79ea64ae063c55ff9b37a6276a46b94ba"],"generate.o":[2496032,"d597a87956faf800681d643cdc979f80cfe4ca1a875255f14eb9466c62dd8de0"],"prefill.cpp":[511981,"fdd65188e25740cecd104c6f341b5a03b6ff8ccfd4035aba76195d8bcdc3df29"],"prefill.o":[1470512,"cafa671607fa9a0da825464118b4919deab4b9e2c0f56281a3556f8614f5d0b6"],"qsa_select.dp.cpp":[123635,"fec27873935f5a30723701bdb8fca8f3472751aa14e0295e241e6336a1febbe1"],"qsa_select.dp.o":[373592,"c9643f33268282bb39c9b9128214885aa2e8542fbb924f6c5274cd31c090dfd4"],"strata":[169091240,"549b857782a117f157e0df2d5e7d665ee984c8188adb1216084e17a3f43030a1"],"verify.cpp":[282388,"1fd54a7d876f4c1d79bd9cb8a99c163e5713d385634050812e4bb485b07fb362"],"verify.o":[1041432,"6d095d15d21fbb9a8b454ffbec95ed2e49f3183061e145d02b8058ef28af84da"]}
SHORT_BCS = bool(BCS and ARENA in ("short_time","short_dist"))
TEACHER = os.environ.get("STRATA_ROW_SHORT_TEACHER")
BCS_REV = "4ee4f7986a97a659bc4e5311e46658146e28fef3"
BCS_PRODUCTS = {"strata": [167437664, "1dcd2d2eee5b574fab8dc697526e848ab4a26451853f04a8115df0d271d15071"], "sweep.cpp": [21069, "7034bb8883cc777cac88cc8edf33569378433597265ced3be65340bc1b980437"], "sweep.o": [607152, "43f037a8aac43ad34c92bbcfaff7ec02fc9c10e0cae5c298c134d0c7a7245e32"]}
BRIDGE = BCS or os.environ.get("STRATA_ROW_BRIDGE_DIR")
BRIDGE_REV = "05e4f7efc351a33427a41e652ea0cdb52a8551eb"
PRIOR_LAYER = {
    2049:("fa4ef1568597","2289a4b34fb4e889 a69a573bcafce1f5 3a6bee1686c539f1 f0598e52fa427fd4 2a13bce2e06c944e 958,1510"),
    1550:("94d900ff08ca","ba8319dbd4d93b1c c98b5998bf0aaed3 c8955b5ea5b22988 c010669119c8f451 7aac770bd80ec494 1032,361"),
    513:("e3fae409489a","7136e3338dd20753 f8cdd06be285805e 8095de83dff6e83a fb47fb96eba317d2 6176afd804bbead0 11198,6251"),
    1024:("b5af7a6843a7","2aa1bfb512b240e0 889db5316f5a69d8 a007f9a4b372caf4 8d5c61399c8da3a7 902b3ac128b53dc9 72626,697"),
    2048:("4df8e9bd77ed","72288bb9d7d7f1f6 6c215eb576700635 776ddad88657e9b7 278d4013b1c96ff8 81ac2fe7321cd99f 524,381"),
}
BRIDGE_PRODUCTS = {"strata": [167433144, "e0b683283158a5da4021be24d02d3893574ccd0178b1be84e5a86a6faa211011"], "sweep.cpp": [19761, "1f7da203be61619890324b2e267976714de69af7860a0c9d9d9f38a66be76cbf"], "sweep.o": [602288, "3a09b957fdd99fcf215475898c6ccf4f29a340ca2e9bf03e0988f1275cf9ebb5"]}
# Kept slots, baseline spans and peak, bounded spans, additional bytes.
LAYOUTS = {
    1550:(769,749,26,695,104730624), 513:(842,808,26,726,158511104),
    1024:(830,801,26,722,152954880), 2048:(757,738,26,688,96972800),
    2049:(661,660,23,647,25212928), 8192:(516,529,19,529,0),
}
ARENA_REV = "5c9d232d60fae385d67c1bb7210d8a2e91580857"
ARENA_PRODUCTS = {
    'elementwise.dp.cpp': [56917, 'bbe8ca9c853e78f0bcfc625c0c7d51ffa27584b06509037ba804af6a7e87eeae'],
    'elementwise.dp.o': [345216, 'cc6a212d08160511b4451da05bd1595feed6265e320c77f1bdb7d88ce5bd1ee0'],
    'engine_device.o': [330368, 'b900e8ae989d825e1ed7c2a6835969df791935b493801efa1f113114834a3a94'],
    'engine_host.o': [96200, 'f4df61fc9c8b133a0e0a4ca438851a251048b12c0eb8f8d8f5e6a786e43273b6'],
    'expert_layout.cpp': [29801, 'b40639278b3be7cb5bc24e157fb3d1da08f51323b8a245d74f1bc51462437370'],
    'expert_layout.o': [90616, 'c93c69ed5b4a9ba9875a1a766190b37dce40ebcb2618f0c97cd67b9dac20628f'],
    'expert_source.cpp': [192529, 'dc4ee502369e4e197ebdbbcaaf1c2eae80a6e6ba168a71d5abdebd7142002e59'],
    'expert_source.o': [477784, '56e536a634fec5dd0f56f5033183939db4f47b5e90f712b96b36884ceb505d85'],
    'generate.cpp': [1022798, 'a0162fd4152ededb6c21dde91554040c2d73158489aba3d1b0e902845910ee6b'],
    'generate.o': [2396864, '23a7663886bd24d6c5d1e80bfd95f0b1f2650f19221f141f44fb14b92ab0f975'],
    'prefill.cpp': [510370, 'c91795d086db168318dd5d015b3f97b3bc25d5d42c2384462432bc3ef07193c6'],
    'prefill.o': [1427248, 'e90c0e104258f9b5960bdd3115382d7d7456e742949df571c87de0030430a887'],
    'qsa_prompt_attn_esimd.dp.cpp': [47880, '8cb4f8d1ac0b070bb1c2d6dd0d6a9522dac7ed8174479b127de149fef550d0e3'],
    'qsa_prompt_attn_esimd.dp.o': [724064, 'f41e657132b0e84cafe05500fe778c34c028a0059d05bac4624dd43f2e500919'],
    'verify.cpp': [278750, '8f1bfcedeb80fb55ae671efa4b4eccb0647c6af5e6c87af513e1c5116fe2b97a'],
    'verify.o': [949432, 'aa6fee5f3ebc04ed3458f76ae99244a879e94533ee364a3464219932e952ffe1'],
}

# Only an exact reconstruction of the original control needs these.
CONTROL_PRODUCTS = {**ARENA_PRODUCTS,
    'strata': [167424576, 'bfa1c3ca3e4c8a1ac8169faa6eee2978d77a136842cf3a97bba0a5fd29efffce'],
    'sweep.o': [592512, '2a31e40a48536cd8b0c4ba5c2d51397bba7f9135c5c54505758543401d51d25d'],
    'usage_replay': [104120, 'b0f8f452d96fd68870ab94b7fb34f0cb6a230f0057469892ec18c6e2ec00ae7a'],
}


def hc_capacity_trial():
    return (os.environ.get("STRATA_ROW_LONG_BUDGET")=="2112" and ARENA=="long"
            and TAIL and TAIL_MODE=="6" and TG_SELECT=="1" and HC_BANK=="1"
            and HC_DOWN==HC_UP=="2")


def verify():
    if SHORT_ROUTES is not None:
        check(SHORT_ROUTES=="1" and TAIL and TAIL_MODE in ("0","6","8","9") and
              ARENA=="short_time" and not (SHORT_SPLIT or GRAPH_MEMORY or TG_SELECT),
              "short placement diagnostic scope")
    if SHORT_SPLIT is not None:
        check(SHORT_SPLIT in ("1","2") and not GRAPH_MEMORY and TAIL and TAIL_MODE=="6"
              and ARENA=="short_time" and TG_SELECT in (None,"0","1"),"split timing scope")
    if GRAPH_MEMORY is not None:
        check(GRAPH_MEMORY=="1" and TAIL and TAIL_MODE=="6" and ARENA=="short_time"
              and TG_SELECT in (None,"1"),"memory scope")
        check(git(ROOT,"show",sys.argv[1]+":bench/sycl/client_resources.py")==
              (HERE/"client_resources.py").read_bytes(),"memory observer")
    if HC_INTERVAL is not None:
        check(HC_EARLY is not None and HC_INTERVAL=="1","HC interval scope")
    if HC_EARLY is not None:
        check(HC_EARLY in ("0","1") and HC_DOWN==HC_UP=="2" and not hc_capacity_trial(),
              "HC PP overlap scope")
    if HC_DOWN is not None:
        check(HC_UP is not None and HC_DOWN in ("0","1","2"),"HC down selection")
    if HC_UP is not None:
        check(HC_BANK=="1" and HC_UP in ("0","1","2"),"HC up requires bank")
    if HC_BANK is not None:
        check(ARENA=="long" and TG_SELECT=="1" and HC_BANK in ("0","1"),"HC storage scope")
    if TG_SELECT is not None:
        check(TAIL and TAIL_MODE=="6" and ARENA in ("long","replay","short_time")
              and TG_SELECT in ("0","1","2","3"),"TG graph scope")
    if TAIL is not None or TAIL_MODE is not None:
        check(TAIL and TAIL_REV and TAIL_PRODUCTS and BCS and not QK and not TC and TAIL_MODE in ("0","1","2","3","4","5","6","7","8","9") and
              ((ARENA=="replay" and REPLAY_WIDTH=="16384") or
               (ARENA=="short_time" and REPLAY_WIDTH=="16384" and TAIL_MODE not in ("2","7")) or
               ((ARENA=="long" or (ARENA=="coding" and TAIL_MODE in ("0","1") and
                                   os.environ.get("STRATA_ROW_CODING")=="session"))
                and TAIL_MODE not in ("2","7") and os.environ.get("STRATA_ROW_LONG_BCS")=="2" and
                (os.environ.get("STRATA_ROW_LONG_BUDGET")=="1984" or hc_capacity_trial()) and
                "STRATA_ROW_ROPE_DIR" not in os.environ)), "index tail scope")
        from row_tg import index_tail
        git(ROOT,"merge-base","--is-ancestor",TAIL_REV,sys.argv[1])
        index_tail.guard(sys.modules[__name__], TAIL_REV)
        check(route.manifest(Path(TAIL))==TAIL_PRODUCTS, "tail manifest")
        for path,text in index_tail.render(route).items():
            check((Path(TAIL)/path.name).read_text()==text,path)
    if TEACHER is not None:
        check(TEACHER in ("1","prefix","pin","answers","xmx","tc512") and SHORT_BCS and ARENA=="short_dist","teacher scope")
        path=HERE/"row_pp/teacher.py"
        check(git(ROOT,"show",f"{sys.argv[1]}:{path.relative_to(ROOT)}")==path.read_bytes(),path)
    check((QSA is None)==(QSA_DIR is None),"QSA pair")
    if QSA is not None:
        check(QSA_DIR and BCS and QSA_REV and QSA_PRODUCTS and not (TAIL or TC) and
              ((QSA in ("audit","time") and QK=="1" and ARENA=="replay" and REPLAY_WIDTH=="16384")
              or (QSA in ("0","1","2","3") and ARENA=="long" and os.environ.get("STRATA_ROW_LONG_BCS")=="2")),
              "PP tile scope")
    if BCS is not None:
        check(BCS and BRIDGE and BCS_REV and BCS_PRODUCTS and
              ((SHORT_BCS and REPLAY_WIDTH=="16384" and not DENSE and not DET) or
               (ARENA in ("replay","deep") and REPLAY_WIDTH and QK is None) or
               (ARENA=="coding" and os.environ.get("STRATA_ROW_LONG_BCS")=="2") or
               QK=="1" or (ARENA=="long" and os.environ.get("STRATA_ROW_LONG_BCS") in ("0","2"))),
              "unpinned PP BCS")
        git(ROOT,"merge-base","--is-ancestor",BCS_REV,sys.argv[1])
        path=HERE/"row_pp/bcs_build.py"
        check(git(ROOT,"show",BCS_REV+":"+str(path.relative_to(ROOT)))==path.read_bytes(),path)
        from row_pp.bcs_build import render as bcs_render
        check(route.manifest(Path(BCS))==BCS_PRODUCTS and
              (Path(BCS)/"sweep.cpp").read_text()==bcs_render(),"BCS manifest")
        if QSA is not None:
            git(ROOT,"merge-base","--is-ancestor",QSA_REV,sys.argv[1])
            path=HERE/"row_pp/qsa_build.py"
            check(git(ROOT,"show",QSA_REV+":"+str(path.relative_to(ROOT)))==path.read_bytes(),path)
            from row_pp.qsa_build import render
            check(route.manifest(Path(QSA_DIR))==QSA_PRODUCTS and
                  all((Path(QSA_DIR)/p.name).read_text()==src for p,src in render(route).items()),
                  "QSA manifest")
    if TC is not None:
        check(TC and BCS and "STRATA_ROW_TC_BUILD" not in os.environ and
              (QK=="1" or (ARENA=="long" and os.environ.get("STRATA_ROW_LONG_TC") in ("0","2"))),
              "TC scope")
        path=HERE/"row_pp/tc_build.py"
        check(git(ROOT,"show",TC_REV+":"+str(path.relative_to(ROOT)))==path.read_bytes(),"TC recipe")
        git(ROOT,"merge-base","--is-ancestor",TC_REV,sys.argv[1])
        from row_pp.tc_build import render as tc_render
        check(route.manifest(Path(TC))==TC_PRODUCTS,"TC manifest")
        for path,text in tc_render(route).items():
            check((Path(TC)/path.name).read_text()==text,path)
    if QK is not None:
        check(QK=="1" and ARENA=="replay" and REPLAY_WIDTH=="16384" and BRIDGE,"QK scope")
    if REPLAY_WIDTH is not None:
        check(BRIDGE and (SHORT_BCS or (ARENA=="replay" and REPLAY_WIDTH in ("8192","16384")) or
                          (ARENA=="deep" and REPLAY_WIDTH=="8192")),"placement replay scope")
        path=HERE/"row_pp/residency.py"
        check(git(ROOT,"show",f"{sys.argv[1]}:{path.relative_to(ROOT)}")==path.read_bytes(),path)
    check(DET is None or (DET=="2" and ARENA=="short_state"),"BF16 diagnostic scope")
    check(DENSE is None or (DENSE=="1" and (ARENA=="short_state" or (BRIDGE and ARENA in ("short_time","short_dist")) )),"dense state scope")
    if ARENA=="deep":
        check(BRIDGE and os.environ.get("STRATA_ROW_EXTENT") in ("32768","262144","1048576"),
              "deep scope")
    if BRIDGE and ARENA=="short_dist" and not SHORT_BCS:
        check(DENSE=="1","dense comparison only")
    if BRIDGE is not None:
        check(ARENA in ("short","short_time","short_state","short_dist","replay","deep","long","coding"),"bridge scope")
        git(ROOT,"merge-base","--is-ancestor",BRIDGE_REV,sys.argv[1])
        for name in ("bridge.inc","build.py","spans.hpp"):
            path=HERE/"row_pp"/name
            check(git(ROOT,"show",BRIDGE_REV+":"+str(path.relative_to(ROOT)))==path.read_bytes(),name)
        if BCS:
            check("STRATA_ROW_BRIDGE_DIR" not in os.environ, "ambiguous bridge build")
        else:
            from row_pp.build import render
            check(route.manifest(Path(BRIDGE))==BRIDGE_PRODUCTS and
                  (Path(BRIDGE)/"sweep.cpp").read_text()==render(),"bridge manifest")
    if ARENA is None:
        context.verify()
    else:
        entry = HERE/"row_http.py" if ARENA in ("http","probe","edge","pin","long","coding") else Path(__file__)
        check(ARENA in ("deep","short_state","short_dist","short_time","short_lp","short","gdn","wide","screen","replay","http","probe","edge","pin","long","coding") and ARENA_PRODUCTS and
              "STRATA_ROW_SERVICE_SMOKE" not in os.environ and Path(sys.argv[0]).resolve()==entry.resolve(),
              "unverified arena worker")
        route.inputs()
        git(ROOT,"merge-base","--is-ancestor",ARENA_REV,sys.argv[1])
        git(ROOT,"diff","--exit-code",ARENA_REV,sys.argv[1],"--",
            "bench/sycl/row_int","include/strata/sycl","tools/sycl/qwen4_row_pack.py")
        check(git(ROOT,"show",f"{sys.argv[1]}:{context.SELF}")==Path(context.__file__).read_bytes(),
              "context helper")
        check(route.manifest(route.WORK)==(ARENA_PRODUCTS if BRIDGE else CONTROL_PRODUCTS),"arena product mismatch")
        for path, text in route.sources().items():
            check((route.WORK/path.name).read_text()==text,path)
    name = (HERE / "row_service.py").relative_to(ROOT)
    check(git(ROOT, "show", f"{sys.argv[1]}:{name}") == (ROOT/name).read_bytes(), name)


def options():
    args, child = context.options(route.WORK, route.CONTEXT)
    check("STRATA_ROW_QSA_TILE" not in child,"unexpected PP tile override")
    if QSA in ("0","1","2","3"):
        child["STRATA_ROW_QSA_TILE"]=QSA
    args[0] = (Path(QSA_DIR or TAIL or TC or BCS or BRIDGE) if BRIDGE else route.WORK) / "strata"
    if TAIL:
        child["STRATA_ROW_TG_TAIL"]=TAIL_MODE
        if TG_SELECT is not None:
            check(not set(child).intersection({"STRATA_ROW_TG_SELECT","STRATA_QSA_TOPK_SCAN",
                      "STRATA_QSA_SCORES_TRANSPOSED","STRATA_TOPK_OLD","STRATA_SCORES_MULTI",
                      "STRATA_QSA_EARLY_EXIT"}),"TG selector override")
            child["STRATA_ROW_TG_SELECT"]=TG_SELECT
            if HC_BANK is not None:
                child["STRATA_ROW_HC_BANK"]=HC_BANK
                if HC_INTERVAL is not None:
                    child["STRATA_ROW_HC_INTERVAL"]=HC_INTERVAL
                if HC_EARLY is not None:
                    child["STRATA_ROW_HC_PP_EARLY"]=HC_EARLY
                if HC_UP is not None:
                    child["STRATA_ROW_HC_UP"]=HC_UP
                    if HC_DOWN is not None:
                        child["STRATA_ROW_HC_DOWN"]=HC_DOWN
    # Same DFlash2 setting as the row-v1 multi-request path in mixed.py.
    args[args.index("--draft-conf")+1] = "0.4"
    at = args.index("--adapt-every")
    check(args[at+1]=="0" and "--adapt-swaps" not in args, "automatic exchange")
    del args[at:at+2]
    child.update(STRATA_ROW_CHECK_COPY="1", STRATA_QWEN4_RES_CHECK="1",
                 STRATA_ROW_CHECK_POLICY="1", STRATA_QWEN4_DECODE_ROUTES="1")
    check("STRATA_ROW_ROUTE_FILE" not in child, "single use route recorder")
    if REPLAY_WIDTH:
        ix=args.index("--expert-cache")+1
        check(args[ix]=="1420" and args[args.index("--expert-profile")+1]==
              SOURCE/"terminal/data/qwen4_strp_ranks.bin","replay profile")
        args[ix]="1984"
        child["STRATA_QWEN4_LM_MAX_W"]=REPLAY_WIDTH
        if REPLAY_WIDTH=="16384":
            child["STRATA_QWEN4_PREFILL_GDN"]="2"
    return args, child


VOCAB = 248320


def distribution(line, token):
    # The server omits the selected ID from allowed and emits its LP first.
    tag, chosen, *rest = line.split()
    check(tag==b"LP" and len(rest)==VOCAB-1 and 0<=token<VOCAB, "LP coverage")
    values = [float(chosen)]
    for i,entry in enumerate(rest):
        index,lp = entry.split(b":")
        check(int(index)==i+(i>=token), "LP order")
        values.append(float(lp))
    values.insert(token,values.pop(0))
    check(all(math.isfinite(v) and v<=0 for v in values) and
          max(values)==values[token], "LP range or greedy")
    norm=math.fsum(map(math.exp,values))
    check(abs(norm-1)<6e-7, "LP normalization")
    correction=math.log(norm)
    return [v-correction for v in values]


def divergence(a,b):
    p,q = list(map(math.exp,a)),list(map(math.exp,b))
    mix = [max(u,v)+math.log1p(math.exp(-abs(u-v)))-math.log(2) for u,v in zip(a,b)]
    def kl(prob,lp,lq):
        return math.fsum(w*(x-y) for w,x,y in zip(prob,lp,lq))
    return (kl(p,a,b),kl(q,b,a),(kl(p,a,mix)+kl(q,b,mix))/2,
            math.fsum(abs(u-v) for u,v in zip(p,q))/2)


def exchange(proc, ids, limit, stop):
    def command(line):
        proc.stdin.write((line+"\n").encode())
        proc.stdin.flush()

    lp = "logprobs=20 " if ARENA=="short_lp" else ""
    if ARENA in ("short_dist","short_state"):
        lp = "logprobs=1 allowed="+",".join(map(str,range(VOCAB)))+" "
    command(f"GEN {limit} temperature=0 " + lp + ",".join(map(str, ids)))
    lines, out, sent = [], [], False
    for line in proc.stdout:
        bound = 8<<20 if ARENA in ("short_dist","short_state") and line.startswith(b"LP ") else 1<<20
        check(len(lines)<100000 and 0<len(line)<bound, "protocol bound")
        if line == b"ROWEND\n":
            check(sent == bool(stop), "STOP not exercised")
            if out:
                print("last token to ROWEND s", time.monotonic()-last, flush=True)
            return lines, out
        check(not line.startswith((b"ERR",b"FATAL",b"SERR")), line[:160])
        lines.append(line)
        if line.startswith(b"T "):
            last = time.monotonic()
            out.append(int(line.split()[1]))
        if not sent and ((stop=="decode" and len(out)>=32) or
                         (stop=="prefill" and line.startswith(b"PP ") and
                          16384<=int(line.split()[1])<len(ids)-1)):
            command("STOP")
            sent = True
    raise RuntimeError("missing request boundary")


def bridge_report(log, rows, on, loan):
    kept,base,peak,bounded,extra=LAYOUTS[rows]
    check(int(loan)==1442-kept,"bridge loan")
    reports=re.findall(rb"^ROWBRIDGE (\d+) (\d+)$",log,re.M)
    check(reports==([(b"1",str(extra).encode())] if on else []),"bridge coverage")
    spans=[tuple(map(int,x)) for x in re.findall(rb"^ROWPPARENA (\d+) (\d+) (\d+)$",log,re.M)]
    expected=(1,bounded,19) if on else (int(peak<=19),base,peak)
    check(spans==[expected],("bridge spans",spans))


def audit_replay(label, log, plan, owners, reports, spans, done, resume, *, bridge=True):
    from row_pp.residency import ColdProfile, TOTAL, stride
    profile=ColdProfile(SOURCE/"terminal/data/qwen4_strp_ranks.bin")
    def matches(pattern):
        return [tuple(map(int, row)) for row in re.findall(pattern,log,re.M)]
    boundary,=matches(rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$")
    first,end,slots,capacity,need=boundary
    check(slots==end==profile.slots(1984)==2018,"replay placement")
    layout=profile.plan(slots,need,bridge=bridge)
    check(first==layout["first"] and capacity==layout["capacity"] and
          tuple(map(int,plan))==(slots-first,slots-first),"replay workspace")
    traffic=matches(rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=\d+ valid=1$")
    (begin,count,width,chunk,cap),=matches(rb"^Q4 prefill calls=1 begin=(\d+) count=(\d+) route=layer width=(\d+) chunk=(\d+) slots=\d+ capacity=(\d+) refilled=\d+$")
    if not TC:
        check(chunk==2048,"replay chunk")
    check(cap==capacity and begin==resume and width==min(count,int(REPLAY_WIDTH)),"replay shape")
    read=int(done[14]) if label=="interrupted" else count
    windows=(read+width-1)//width
    check(len(owners)==len(traffic)==len(spans)==windows>0 and
          len(reports)==(windows if bridge else 0),"replay coverage")
    check(all(f==first for f,_ in owners) and
          (not bridge or all(a==1 and 0<p<=19 for a,_,p in spans))
          and all(s+r==TOTAL for s,r in traffic),"replay transfer")
    if BCS:
        uploads=matches(rb"^ROWUPLOAD (\d+) (\d+) (\d+)$")
        check(uploads==[(2,40,sent) if bridge else (0,0,0) for sent,_ in traffic],
              "replay copy dispatch")
        rows=[min(width,read-at) for at in range(0,read,width)]
        qsa=matches(rb"^Q4QSA mask=(\d+) check=0 rows=(\d+) select=(\d+) attn=(\d+) ")
        check(qsa==[(5,n,10*n,10*n) for n in rows],"replay QK dispatch")
        print("BCS coverage",label,len(uploads),sum(u[2] for u in uploads),sum(rows),flush=True)
    parsed=[tuple(map(int,r)) for r in reports]
    if not bridge:
        check(label=="staged tail" and layout["peak"]>19 and
              owners==[(first,0)]*windows and spans==[(0,layout["runs"],layout["peak"])]*windows
              and traffic==[(layout["sent"],TOTAL-layout["sent"])]*windows,"staged transfer")
    elif label in ("initial","reference","prefix","direct tail"):
        check(not any(n for _,n in owners),"cold owners")
        profile.audit(1984,boundary,parsed,spans,traffic)
    else:
        # Replacements can be smaller than their physical slots.
        for (_,extra),(sent,reused) in zip(parsed,traffic):
            check(extra<=sent and first*stride(0)<=reused+extra<=profile.offset[first],
                  "dynamic byte bounds")
    print("replay shape",label,boundary,count,width,traffic,flush=True)


def short_bcs_report(log, rows, loan, mode, cold):
    from row_pp.residency import ColdProfile, TOTAL
    def records(pattern):
        return [tuple(map(int,m)) for m in re.findall(pattern,log,re.M)]
    traffic=records(rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=\d+ valid=1$")
    uploads=records(rb"^ROWUPLOAD (\d+) (\d+) (\d+)$")
    spans=records(rb"^ROWPPARENA (\d+) (\d+) (\d+)$")
    reports=records(rb"^ROWBRIDGE (\d+) (\d+)$")
    qsa=records(rb"^Q4QSA mask=(\d+) check=0 rows=(\d+) select=(\d+) attn=(\d+) ")
    if not int(loan):
        check(not (traffic or uploads or spans or reports or qsa),"verify used layer kernels")
        return
    boundary,=records(rb"^Q4 loan first=(\d+) end=(\d+) slots=(\d+) bytes=(\d+) need=(\d+)$")
    (sent,reused),=traffic
    check(boundary[1:3]==(2018,2018) and boundary[0]+int(loan)==2018 and sent+reused==TOTAL,
          "short placement")
    check(uploads==[(2,40,sent) if mode==2 else (0,0,0)] and qsa==[(5,rows,10*rows,10*rows)],
          "short BCS dispatch")
    check(len(spans)==len(reports)==1 and spans[0][0]==reports[0][0]==1 and
          0<spans[0][2]<=19 and reports[0][1]<=sent,"short bridge")
    if cold:
        ColdProfile(SOURCE/"terminal/data/qwen4_strp_ranks.bin").audit(1984,boundary,reports,spans,traffic)
    print("short upload",mode,rows,sent,reports[0][1],spans[0],flush=True)


def tail_report(data, label):
    if TG_SELECT is not None:
        graphs = re.findall(rb"^ROWGRAPH (\d+) (-?\d+)$",data,re.M)
        captures = re.findall(rb"^ROWSELECT (\d+) (\d+) (\d+) (\d+)$",data,re.M)
        print("selector",label,graphs,captures,flush=True)
        selected=TG_SELECT.encode()
        check(all(mask in (b"-1",selected) for _,mask in graphs) and
              [t for t,mask in graphs if mask==selected]==[t for t,_,_,_ in captures] and
              all((mask,a,b)==(selected,b"10",b"10") for _,mask,a,b in captures),
              "selector captures")
        if label=="long":
            check([t for t,m in graphs if m==b"-1"]==[b"3"] and
                  sorted(int(t) for t,_,_,_ in captures)==list(range(1,9)),
                  "PP and TG graphs")
        if HC_BANK is not None:
            pools = re.findall(rb"^ROWHCPOOL (\d+) (\d+)$",data,re.M)
            loads = re.findall(rb"^ROWHCLOAD (.+)$",data,re.M)
            pp = re.findall(rb"^ROWHCLM (\d+)$",data,re.M)
            seen = re.findall(rb"^ROWHCVERIFY (\d+) (\d+)$",data,re.M)
            print("HC bank",HC_BANK,pools,loads,pp,seen,flush=True)
            enabled = int(HC_BANK)
            check(label=="long" and len(pools)==1 and
                  int(pools[0][0])-int(pools[0][1])==enabled*(640<<20) and
                  loads==[b"160 356515840 16777216 16777216"]*enabled and
                  pp==[b"16384",b"16381"]*enabled and
                  seen==[(t,b"1" if mask==selected else b"0") for t,mask in graphs]*enabled,
                  "HC load or capture coverage")
            if HC_EARLY is not None:
                early = re.findall(rb"^ROWHCEARLY (-?\d+)$",data,re.M)
                print("HC early",early,flush=True)
                check(early==[b"39" if HC_EARLY=="1" else b"-1"]*2,"HC prepared layers")
            if HC_INTERVAL:
                ns = [tuple(map(int,x.split())) for x in re.findall(rb"^ROWHCGAP (.+)$",data,re.M)]
                sched = re.findall(rb"^ROWHCSCHED (\S+) (\d+) (\d+) (\d+)$",data,re.M)
                cost = list(map(int,re.findall(rb"^ROWHCOST (\d+)$",data,re.M)))
                busy, = re.findall(rb"^ROWHCBUSY (\d+) (\d+)$",data,re.M)
                print("HC intervals",ns,sched,cost,tuple(map(int,busy)),flush=True)
                check(min(map(int,busy))>0,"HC host counters")
                check(len(ns)==2 and len(cost)==2 and sum(cost)<10000000 and
                      len(sched)==6 and {s[0] for s in sched}==
                      {b"request",*(f"strata-pool-{i}".encode() for i in range(5))},
                      "HC interval coverage")
                for control,initial,rest,wall,cpu,gap in ns:
                    tags = 119 if HC_EARLY=="1" else 80
                    check(min(initial,rest,wall,cpu)>0 and control*tags/32<10000000
                          and (gap>0 if HC_EARLY=="1" else gap==0),
                          "HC interval cost or gap")
            if HC_UP is not None:
                up = re.findall(rb"^ROWHCUP (\d+) (\d+)$",data,re.M)
                print("HC up",HC_UP,up,flush=True)
                check(up==[(t,b"80" if HC_UP=="2" or (int(t)<=4 and HC_UP=="1") else b"0")
                           for t,_,_,_ in captures],"HC up coverage")
            if HC_DOWN is not None:
                down = re.findall(rb"^ROWHCDOWN (\d+) (\d+)$",data,re.M)
                print("HC down",HC_DOWN,down,flush=True)
                check(down==[(t,b"80" if HC_DOWN=="2" or (int(t)<=4 and HC_DOWN=="1") else b"0")
                             for t,_,_,_ in captures],"HC down coverage")
        if label=="initial":
            check(captures,"missing decode capture")
    counts, = re.findall(rb"^ROWBATCH (\d+) (\d+)$",data,re.M)
    sent, visible = map(int,counts)
    check(sent==visible, "pending transfer on release")
    report, = re.findall(rb"^ROWTAIL (.+)$",data,re.M)
    mode,windows,active,size,hits,end,fill,clear = map(int,report.split())
    print("index tail",label,report,flush=True)
    check(str(mode)==TAIL_MODE and end==(32848 if mode in (2,7) else 130048),"tail mode")
    warmup = 64 if mode in (8,9) else 16
    if mode in (8,9) and label in ("initial","long"):
        check(windows>warmup,"deferred placement not reached")
    if not mode or windows<=warmup or (mode in (2,7) and label=="continuation"):
        check(not any((active,size,hits,fill,clear,sent)), "tail disabled")
        return
    if mode in (2,3,4):
        expected = windows-17
        check((0<active<expected if mode==2 else active==expected) and
              sent==min(600,4*(active+1)) and sent*1677312<=size<=sent*1939456 and
              (hits>0 if active>=16 or mode==2 else hits>=0) and fill>0 and clear>0,
              "partial index handoff")
        return
    check(sent==600,"eager placement")
    check(600*1677312<=size<=600*1939456 and hits>0 and fill>0 and clear>0,
          "extra experts unused")
    check((0<active<windows-16 if mode==7 else active==windows-warmup), "index handoff")


def exchange_pairs(log):
    # Single adaptation writer. Other threads can log between its fprintf calls.
    remaining = 0
    victim = None
    pairs = []
    for i,line in enumerate(log.splitlines()):
        if line.startswith(b"Q4 swaps"):
            batch = re.fullmatch(rb"Q4 swaps (\d+)",line)
            check(batch and not remaining, "invalid or overlapping swap batch")
            remaining = int(batch[1])
        elif line.startswith(b"ROWVICTIM"):
            src = re.fullmatch(rb"ROWVICTIM (\d+)",line)
            check(src and remaining and victim is None, "unexpected victim")
            victim = src[1]
        elif line.startswith(b"Q4 swap "):
            dst = re.fullmatch(rb"Q4 swap (\d+) \d+ \d+ \d+ \d+",line)
            check(dst and victim is not None, "unexpected swap")
            pairs.append((victim,dst[1]))
            victim = None
            remaining -= 1
        elif victim is not None:
            print("interleaved swap diagnostic",i,line[:80],flush=True)
    check(not remaining, "truncated swap batch")
    return pairs


def turn(session, label, ids, limit, resume, stop=None, bridge=False):
    lines, out = exchange(session.proc, ids, limit, stop)
    check(session.log.tell()<64<<20, "log limit")
    log = session.frame()
    done, = [line.split() for line in lines if line.startswith(b"DONE ")]
    check(lines[-1].split()==done, "unexpected output after DONE")
    if TAIL:
        tail_report(log,label)
    if QK:
        if TC:
            tc_report(log,session)
        qk_report(log,session.qk,bcs=getattr(session,"bcs",None),tile=session.tile)
    owners = [(int(a),int(b)) for a,b in re.findall(rb"^ROWOWNERS (\d+) (\d+)$",log,re.M)]
    plan, = re.findall(rb"^Q4 prefill calls=.* slots=(\d+) capacity=\d+ refilled=(\d+)$",log,re.M)
    tables = re.findall(rb"^Q4 residency checked entries=(\d+) occupied=(\d+)$",log,re.M)
    swaps = exchange_pairs(log)
    cross = sum(src!=dst for src,dst in swaps)
    copies = log.count(b"ROWCOPY checked=19524485120\n")
    if ARENA:
        spans = [tuple(map(int,rec)) for rec in re.findall(rb"^ROWPPARENA (\d+) (\d+) (\d+)$",log,re.M)]
        print(label,"arena",spans,flush=True)
        if ARENA=="deep":
            prefix=label=="prefix"
            count=(len(ids)-resume-2)//8192+1
            check(copies==count and copies>0 and prefix==(resume==0),"window count")
            check(re.findall(rb"^ROWREAD (.*)$",log,re.M)==
                  [f"{resume} {len(ids)-1} layer".encode()],"deep dispatch")
            route.check_case("deep",ids,lines,log)
            reports=re.findall(rb"^ROWBRIDGE (\d+) (\d+)$",log,re.M)
            if REPLAY_WIDTH:
                audit_replay(label,log,plan,owners,reports,spans,done,resume,bridge=bridge)
            else:
                kept,expected,extra=(516,(1,529,19),0) if prefix else (
                    612,(1,607,19) if bridge else (0,617,23),19394560)
                check(reports==([(b"1",str(extra).encode())]*count if bridge else []),"deep bridge")
                check(spans==[expected]*count and owners==[(kept,0)]*count
                      and plan==(str(1442-kept).encode(),)*2,"deep layout")
        if BRIDGE and ARENA=="replay":
            reports=re.findall(rb"^ROWBRIDGE (\d+) (\d+)$",log,re.M)
            print(label,"bridge",reports,flush=True)
            check(len(reports)==copies and all(ok==b"1" for ok,_ in reports)
                  and all(active for active,_,_ in spans),"direct replay coverage")
            if REPLAY_WIDTH:
                audit_replay(label, log, plan, owners, reports, spans, done, resume)
            if label=="continuation":
                check(any(int(extra)>0 for _,extra in reports),"no changed-owner bridging")
        if ARENA=="gdn":
            rows=32764 if len(ids)==32769 else len(ids)-1
            width=min(rows,16384)
            check(f"Q4 prefill calls=1 begin=0 count={rows} route=layer width={width} chunk=2048 ".encode()
                  in log and copies==(rows+width-1)//width,"GDN layer coverage")
            print(label,"GDN rows/tail",rows,rows%2048,flush=True)
        if ARENA=="wide":
            width={"base":8192,"wider":16384}[label]
            turn=max(i for i,tok in enumerate(ids) if tok==248045)
            check(turn==32764,"fixture assistant header")
            count=(turn+width-1)//width
            kept,_=owners[0]
            check(len(ids)==32769 and copies==count and owners==[(kept,0)]*count
                  and kept+int(plan[0])==1442 and 128<=kept<=516,"width placement")
            check(len(set(spans))==1 and spans[0][0]==1,"width direct path")
            check(f"Q4 prefill calls=1 begin=0 count={turn} route=layer width={width} chunk=2048 ".encode()
                  in log,"width dispatch")
            sizes=re.findall(rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=(\d+) allocated=(\d+) valid=1$",log,re.M)
            print(label,"sweeps",sizes,flush=True)
            check(len(sizes)==count and len({r[:2] for r in sizes})==1 and
                  sum(map(int,sizes[0][:2]))==19524485120,"window traffic")
            # Sweep::bank has one 2368-byte Token per actual input row.
            fixed={int(r[2])-2368*min(width,turn-i*width) for i,r in enumerate(sizes)}
            check(len(fixed)==1 and min(fixed)>0,"window allocation")
        if label in ("staged","direct","fallback"):
            kept,loan = {8193:(516,926),4097:(612,830)}[len(ids)]
            check(plan==(str(loan).encode(),)*2 and owners==[(kept,0)],"screen placement")
        if label=="staged":
            check(not spans,"unexpected arena")
        else:
            check(len(spans)==copies and all(on==int(peak<=19) for on,_,peak in spans),"arena dispatch")
            if not REPLAY_WIDTH and label in ("initial","reference","direct"):
                check(spans==[(1,529,19)]*copies and plan==(b"926",b"926")
                      and owners==[(516,0)]*copies,"initial arena")
            if label=="fallback":
                check(spans==[(0,617,23)],"missing fallback")
    extent = re.findall(rb"^strata serve: STATE_HASH L=(\d+) ",log,re.M)
    cpu = re.findall(rb"^ROWPROCESS (pp|refill|gap|tg) (\d+) (\d+) (\d+) \d+ \d+$",log,re.M)
    print(label, "done", done, "owners", owners, "loan/refill", plan, "copies", copies,
          "published tables", len(tables), "swaps/cross", len(swaps), cross, "live", extent,
          "output", hashlib.sha256(",".join(map(str,out)).encode()).hexdigest(), flush=True)
    print("wall/user/system us",cpu,flush=True)
    check([v[0] for v in cpu]==[b"pp",b"refill",b"gap",b"tg"],"CPU accounting")
    check(all(0<=token<248320 for token in out) and len(out)==int(done[1])<=limit, "output")
    check(int(done[2])==len(ids) and int(done[8])==resume, "prompt")
    for field in (b"REUSED",b"RESUME"):
        check([int(s.split()[1]) for s in lines if s.startswith(field+b" ")]==[resume],field)
    verify_only = ARENA in ("short","short_lp","short_dist","short_state") and (label=="forced" or len(ids)-1 <= int(label.split("/")[0]))
    check(plan[0]==plan[1] and (int(plan[0])==0 if verify_only else int(plan[0])>0), "loan return")
    check(copies==len(owners) and (copies==0 if verify_only else copies>0), "expert bytes")
    slots=2018 if REPLAY_WIDTH else 1442
    check(all(row==(b"10240",str(slots).encode()) for row in tables), "publication")
    check(all(0<=changed<=first<=slots for first,changed in owners), "owners")
    if stop:
        check(done[5]==b"cancel" and len(out)<limit, "cancellation")
    elif ARENA in ("gdn","short","short_lp","short_dist","short_state"):
        eos={248044,248046}
        check(limit==2 and out and not eos.intersection(out[:-1]) and
              ((done[5]==b"length" and len(out)==limit and out[-1] not in eos) or
               (done[5]==b"stop" and out[-1] in eos)), "GDN termination")
        if len(ids)==4098:
            check(out==[248044],"one-row tail control EOS")
    elif ARENA=="screen" and len(ids)==4097:
        check(done[5]==b"stop" and len(out)==limit==2 and
              hashlib.sha256(",".join(map(str,out)).encode()).hexdigest()==
              "ffa0e0314552c8c0731d98c60ee487948e153ca4e0139182dd42cf822fabdc83",
              "fallback EOS fixture")
    else:
        check(done[5]==b"length" and len(out)==limit,"fixture length")
    if stop=="prefill":
        check(not out and 16384<=int(done[14])<len(ids)-1 and not extent, "prefill STOP")
    else:
        check(int(done[14])+resume==len(ids), "read")
        check(extent==[str(len(ids)+len(out)-1).encode()], "decode commit extent")
        visits = re.findall(rb"^ROWREAD (\d+) (\d+) (\w+)$",log,re.M)
        if ARENA in ("short","short_lp","short_dist","short_state"):
            rows = len(ids)-1
            check(visits==[(b"0", str(rows).encode(), b"verify" if verify_only else b"layer")],
                  "short dispatch")
            if not verify_only:
                tc = min(2048,1 << ((rows-1).bit_length()-1))
                if ARENA in ("short_dist","short_state"):
                    tc = int(label.split("/")[1])
                expected = f"Q4 prefill calls=1 begin=0 count={rows} route=layer width={rows} chunk={tc} "
                check(copies==1 and owners==[(slots-int(plan[0]),0)] and expected.encode() in log,
                      "short layer loan")
                if ARENA=="short_state":
                    expected=(757,738) if tc==1024 else (805,778)
                    check((owners[0][0],spans[0][1])==expected and spans[0][::2]==(0,26)
                          and b"ROWBRIDGE " not in log,"state comparison staging")
                elif BRIDGE and not SHORT_BCS:
                    bridge_report(log,rows,bridge,plan[0])
            if SHORT_BCS:
                short_bcs_report(log,rows,plan[0],session.bcs,True)
        if ARENA=="wide":
            print(label,"prefill segments",visits,flush=True)
            check(visits==[(b"0",b"32764",b"layer"),(b"32764",b"32768",b"verify")],
                  "cache boundary")
        pos = resume
        for start,end,kind in visits:
            check(int(start)==pos<int(end) and kind in (b"layer",b"verify"), "read interval")
            pos = int(end)
        check(pos==len(ids)-1, "prompt coverage")
        windows = re.findall(rb"^strata qwen4 decode window: position=(\d+) generated=(\d+) width=(\d+) "
                             rb"accepted=(\d+) committed=(\d+)$", log, re.M)
        emitted = offered = accepted = 0
        for row in windows:
            p, n, width, hits, commit = map(int,row)
            check(p==pos+emitted and n==emitted and 1<=commit<=width<=min(8,limit-emitted)
                  and hits==commit-1, "decode interval")
            emitted += commit
            offered += width-1
            accepted += hits
        check((emitted,accepted,offered)==(len(out),int(done[6]),int(done[7])),"decode totals")
        check(b"ROWRECENT " in log and 0<=int(done[6])<=int(done[7])
              and (limit==2 or (ARENA=="deep" and label=="prefix" and limit==1) or int(done[7])>0),
              "automatic draft policy")
    if label=="initial":
        # Swap selection is logged before publication. Exclude the final batch,
        # which may remain pending until the following request.
        counts = [int(v) for v in re.findall(rb"^Q4 swaps (\d+)$",log,re.M) if int(v)]
        check(sum(counts)==len(swaps) and len(counts)-1<=len(tables)<=len(counts)
              and tables and not any(n for _,n in owners), "exchange coverage")
        check(any(src!=dst for src,dst in swaps[:sum(counts[:-1])]), "published cross-layer swap")
    if label=="continuation":
        check(tables and any(n for _,n in owners), "changed resident prefix and published swaps")
    if stop == "prefill":
        return out, None
    row, = re.findall(rb"^strata serve: STATE_HASH L=([^\n]+)$", log, re.M)
    layers, = re.findall(rb"^strata serve: STATE_HASH_GDN (.*)$", log, re.M)
    check(len(layers.split())==30,"GDN layers")
    fields = dict(entry.split(b"=",1) for entry in row.split()[1:])
    state = tuple(fields[k] for k in (b"gdn",b"ple",b"tail",b"pooled",b"kv",b"ple_prev"))
    print(label,"target",b" ".join(state),flush=True)
    if TAIL and label=="initial" and limit==256:
        check(hashlib.sha256(",".join(map(str,out[:128])).encode()).hexdigest()==
              "e44d41050f9972d447ad548c4aab94026878859cee40218f742f72e70e2b139b",
              "original initial prefix")
    elif TAIL and label=="initial":
        sha=hashlib.sha256(",".join(map(str,out)).encode()).hexdigest()
        check(sha=="e44d41050f9972d447ad548c4aab94026878859cee40218f742f72e70e2b139b"
              and b" ".join(state)==b"6f122b8c1a897d4b dabdf1d8af8f8734 54ae5c1ddad0dbee 2b74bc8d49f2bb33 77caa0664e514017 14520,4716",
              "original initial reply and state")
    if BRIDGE and ARENA=="short":
        rows=len(ids)-1
        sha=hashlib.sha256(",".join(map(str,out)).encode()).hexdigest()
        if rows in PRIOR_LAYER:
            check((sha[:12],b" ".join(state).decode())==PRIOR_LAYER[rows],"previous layer reference")
        else:
            check(rows==8192 and sha.startswith("b199d199f096d05e"),"direct control")
    if ARENA in ("short_dist","short_state"):
        records = [line for line in lines if line.startswith(b"LP ")]
        check(len(out)==len(records)==2,"LP outputs")
        for token,line in zip(out,records):
            distribution(line,token)
        return out,state,layers,records
    if ARENA=="short_lp":
        records = [line.split()[1:] for line in lines if line.startswith(b"LP ")]
        expected = ("4df8e9bd77edb8ea132f8eae4dd1fd9a6315aadabf23d52c40240140b3c8f6b5" if label=="512"
                    else "3d2457a54b2b81229de26b22711f1583b1d76537fd7d0d07e606adfaf64128c9")
        check(len(records)==len(out)==2 and
              hashlib.sha256(",".join(map(str,out)).encode()).hexdigest()==expected,
              "original output without LP observer")
        for token, record in zip(out,records):
            ranked=[(int(i),float(v)) for i,v in (entry.split(b":") for entry in record[1:])]
            check(len(set(i for i,_ in ranked))==20 and ranked[0]==(token,float(record[0]))
                  and all(math.isfinite(v) and v<=0 for _,v in ranked)
                  and ranked==sorted(ranked,key=lambda pair:-pair[1]),"logprob ranking")
            print("short ranking",label,ranked,flush=True)
        return out,state,layers,records
    if ARENA=="gdn":
        return out,(state,layers,spans,owners,plan,done[5])
    return out, (state,layers)


def tc_report(log,session):
    arm = session.tc
    plan, = re.findall(rb"^Q4 prefill calls=1 begin=0 count=32764 route=layer width=16384 chunk=(\d+) ",log,re.M)
    check(int(plan)==(4096 if arm=="2" else 2048),"TC plan")
    rows = [tuple(map(int,r)) for r in re.findall(rb"^ROWSB (\d+) (\d+) (\d+)$",log,re.M)]
    print("TC partitions",arm,rows,flush=True)
    expected = [(i,min(2048,w-i)) for w in (16384,16380) for i in range(0,w,2048)]
    if session.audit:
        check([(i,n) for i,n,_ in rows]==expected and all(n<=cap for _,n,cap in rows),"PLE slices")
    else:
        check(not rows,"clean TC trace")
    loan, = re.findall(rb"^Q4 loan first=(\d+) end=2018 slots=2018 bytes=(\d+) need=(\d+)$",log,re.M)
    traffic=re.findall(rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) reused=",log,re.M)
    check(len(traffic)==2 and traffic[0]==traffic[1],"TC traffic")
    session.layout=tuple(map(int,loan))+(int(traffic[0]),)


def qk_report(log, mask, tail=16380, bcs=None, *, sent=None, tile=QSA):
    if QSA is not None:
        entries=re.findall(rb"^ROWQSA (\S+) (\d+)$",log,re.M)
        sizes=[int(n) for _,n in entries]
        print("QSA tiles",tile,len(entries),sum(sizes),flush=True)
        check(len(entries)==160 and all(m==tile.encode() for m,_ in entries)
              and sum(sizes[:80])==163840 and sum(sizes[80:])==10*tail,"QSA coverage")
    if BCS:
        uploads=re.findall(rb"^ROWUPLOAD (\d+) (\d+) (\d+)$",log,re.M)
        actual=[tuple(map(int,r)) for r in uploads]
        print("PP uploads",actual,flush=True)
        if sent is None:
            sent = int(re.search(rb"^ROWSWEEP mode=5 layers=40 sent=(\d+) ",log,re.M)[1]) if TC else 18027282432
        check(bcs in (0,1,2) and actual==[(bcs,40,sent) if bcs else (0,0,0)]*2,
              "copy list dispatch")
    reports=re.findall(rb"^Q4QSA mask=(\d+) check=0 rows=(\d+) select=(\d+) attn=(\d+) ",log,re.M)
    values=[tuple(map(int,r)) for r in reports]
    print("QK coverage",values,flush=True)
    check(values==[(mask,n,n*10,n*10*(mask&1)) for n in (16384,tail)],"QK dispatch")


def qk_time(session, ids):
    lines,out=exchange(session.proc,ids,128,None)
    log=session.frame()
    done,=[s.split() for s in lines if s.startswith(b"DONE ")]
    check(lines[-1].split()==done and int(done[1])==len(out)==128 and
          int(done[2])==int(done[14])==len(ids) and int(done[8])==0 and
          done[5:8]==[b"length",b"78",b"151"],"clean request")
    check(not any(tag in log for tag in (b"ROWPLE ",b"STATE_HASH ",b"ROWCOPY ")), "observer")
    if TC:
        tc_report(log,session)
    qk_report(log,session.qk,bcs=getattr(session,"bcs",None),tile=session.tile)
    plan,=re.findall(rb"^Q4 prefill calls=.* slots=(\d+) capacity=\d+ refilled=(\d+)$",log,re.M)
    owners=re.findall(rb"^ROWOWNERS (\d+) (\d+)$",log,re.M)
    spans=re.findall(rb"^ROWPPARENA (\d+) (\d+) (\d+)$",log,re.M)
    reports=re.findall(rb"^ROWBRIDGE (\d+) (\d+)$",log,re.M)
    audit_replay("initial",log,plan,[tuple(map(int,r)) for r in owners],reports,
                 [tuple(map(int,r)) for r in spans],done,0)
    clocks=re.findall(rb"^ROWPROCESS (pp|refill|gap|tg) (\d+) (\d+) (\d+) \d+ \d+$",log,re.M)
    check([v[0] for v in clocks]==[b"pp",b"refill",b"gap",b"tg"] and
          abs(sum(int(v[1]) for v in clocks[:2])/1000-float(done[3]))<1 and
          abs(int(clocks[3][1])/1000-float(done[4]))<1,"phase clocks")
    print("QK timing",*map(float,done[3:5]),clocks,flush=True)
    return out,None


# LP prefixes retained in the 5d9af2ec88 cached margin comparison (D).
TC512_ANCHORS = {
    "ja": ("ca71f8cb88c1","0c29cadbcad7","48904f84b66d"),
    "en": ("f4c9aec2037f","90f85c25922d","6b454aa40191"),
}
# Cached native XMX distributions from 5d9af2ec88 at 1664, 1600, 1536.
XMX_ANCHORS = {
    "ja": (
        "f004a488882bb7f5c54ebdfbca5e44bca8cafc8f69331a2f1328f01ac09a3aa1",
        "9948e64613d4ed05d4e319084beca1d9dad759507f9e3c4955f3de0841c968ab",
        "c34bbcaf19fe57f4c32e1fe11986bffcd4f91745eb0eca48967bc2067f2ca8ce",
    ),
    "en": (
        "9f953f322447c6c4ef4bf34b7e257579694f50f5949cfeda7ae396e335566534",
        "b720a4ce3a0cb0c8e6efd466d66b1904605ce265e1e004b8a7693b3d1a7f8e6b",
        "4ce99372c16fcf1e281494b642ffe1fe7b31503257e0c85127c2a7f479aff868",
    ),
}


def short_predictions(session, screen, initial, anchors=None):
    from row_pp.teacher import ROWS, ANSWER_ROWS
    answer = TEACHER in ("answers","xmx","tc512")
    boundary = initial.index(248045,1) if answer else 0
    check(not answer or (initial.count(248045)==2 and 0<boundary<min(ANSWER_ROWS)-512),
          "assistant boundary")
    verify_path = screen == "2048"
    kind = b"verify" if verify_path else b"layer"
    packet = bytearray()
    positions = ANSWER_ROWS if answer else ROWS
    for i,rows in enumerate(positions):
        resume = boundary if i else 0
        lines,out = exchange(session.proc,initial[:rows+1],2,None)
        log = session.frame()
        done, = [line.split() for line in lines if line.startswith(b"DONE ")]
        check(lines[-1].split()==done and int(done[1])==len(out) and
              int(done[2])==int(done[14])+resume==rows+1 and int(done[8])==resume,
              ("teacher prefix",done,resume))
        for field in (b"REUSED",b"RESUME"):
            check([int(s.split()[1]) for s in lines if s.startswith(field+b" ")]==[resume],field)
        check((len(out)==2 and done[5]==b"length") or
              (0<len(out)<=2 and done[5]==b"stop" and out[-1] in (248044,248046)),"termination")
        head = str(boundary).encode()
        visits = ([(b"0",head,b"verify")] if boundary and not i else [])
        visits.append((head,str(rows).encode(),kind))
        actual = re.findall(rb"^ROWREAD (\d+) (\d+) (\w+)$",log,re.M)
        check(actual==visits,("teacher dispatch",actual,visits))
        (loan,refill), = re.findall(rb"^Q4 prefill calls=.* slots=(\d+) capacity=\d+ refilled=(\d+)$",log,re.M)
        check(loan==refill and (int(loan)==0)==verify_path,"teacher refill")
        short_bcs_report(log,rows-boundary,loan,session.bcs,i==0)
        records = [line for line in lines if line.startswith(b"LP ")]
        check(len(out)==len(records),"teacher coverage")
        sha=hashlib.sha256(records[0]).hexdigest()
        if TEACHER=="tc512" and not verify_path and anchors and i<len(anchors):
            check(sha.startswith(anchors[i]), ("TC512 anchor",screen,rows,sha))
        elif anchors is not None and i<len(anchors):
            check(sha==anchors[i], ("XMX anchor",screen,rows,sha))
        if TEACHER in ("xmx","tc512") and not verify_path:
            span = rows-boundary
            tc = 1024 if span>1024 and TEACHER=="xmx" else 512
            expected = f"Q4 prefill calls=1 begin={boundary} count={span} route=layer width={span} chunk={tc} "
            check(expected.encode() in log, ("layer shape",expected,re.findall(rb"^Q4 prefill calls=.*$",log,re.M)))
        if not answer and i==0:
            expected=("430740cad30839fc967066435d53eaea2fa1e44fc904512e38d4ef7243c6398c" if verify_path
                      else "cc8aae658c0fb75fc0a4e176729815a96cf8a3b6d27c887f67b297aa5717fc2f")
            check(sha==expected,"teacher anchor")
        packet.extend(array.array("d",distribution(records[0],out[0])).tobytes())
        print("prediction",screen,rows,out[0],sha,flush=True)
    return packet


def graph_memory(session, initial):
    import client_resources as xe
    proc = session.proc
    identity = xe.process_stat(Path(f"/proc/{proc.pid}/stat"))
    target = dict(pid=proc.pid, start_ticks=identity["start_ticks"], sid=identity["sid"])
    client_id = None

    def report(label):
        nonlocal client_id
        check(proc.poll() is None, "memory target exited")
        sample = xe.snapshot(target,"0000:05:00.0")
        client, = sample["clients"]
        print("graph rss",label,sample["process"]["rss_pages"]*os.sysconf("SC_PAGE_SIZE"),flush=True)
        check(client_id in (None,client["client_id"]), "Xe client changed")
        client_id = client["client_id"]
        total,resident,shared = (client["memory_bytes"]["drm-"+key+"-vram0"]
                                 for key in ("total","resident","shared"))
        check(0<resident<=total and 0<=shared<=total, "Xe memory counters")
        print("graph bytes",label,client_id,total,resident,shared,flush=True)

    report("ready")
    ids = initial.copy()
    graphs = set()
    for i,width in enumerate([0]+list(range(1,9))*2):
        resume = len(ids)-1 if i else 0
        ids.extend(initial[100:100+width])
        limit = 1 if i else 128
        lines,out = exchange(proc,ids,limit,None)
        log = session.frame()
        done, = [line.split() for line in lines if line.startswith(b"DONE ")]
        check(lines[-1].split()==done and len(out)==int(done[1])==limit and
              done[5] in (b"length",b"stop") and
              int(done[2])==len(ids) and int(done[8])==resume and
              int(done[14])==len(ids)-resume,"graph history")
        tail_report(log,"initial" if not i else str(i))
        new = re.findall(rb"^ROWGRAPH (\d+) (-?\d+)$",log,re.M)
        for t,m in new:
            key = (int(t),int(m))
            check(key not in graphs and 1<=key[0]<=8,"duplicate graph")
            graphs.add(key)
        if i:
            check(not re.search(rb"^ROW(SWEEP|UPLOAD|PPARENA) ",log,re.M),"short PP sweep")
            check((width,-1) in graphs and (i<=8 or not new),"PP graph reuse")
        print("graph reply",i,resume,*done[5:8],hashlib.sha256(array.array("i",out).tobytes()).hexdigest(),flush=True)
        ids.extend(out)
        if i in (0,8,16):
            report(i)
            print("graph set",i,sorted(graphs),flush=True)
    expected = {-1,1} if TG_SELECT else {-1}
    check(graphs=={(t,m) for m in expected for t in range(1,9)},"graph coverage")


def short_pp_routes(log, limit, windows):
    from row_pp.residency import stride
    routes = re.findall(rb"^Q4 routes (.+)$",log,re.M)
    check(len(routes)==40*(8+windows),"PP and TG route coverage")
    ids, placement = hashlib.sha256(), hashlib.sha256()
    for w in range(8):
        jobs = entries = requested = 0
        for layer in range(40):
            row = routes[40*w+layer].split()
            check(len(row)==66 and int(row[0])==layer and row[1]==b"8","PP route order")
            codes = [int(v,16) for v in row[2:]]
            check(all(0<=v<512 for v in codes),"unexpected PP device")
            ids.update(bytes(v & 255 for v in codes))
            placement.update(bytes(v >> 8 for v in codes))
            cpu = [v for v in codes if v<256]
            count = len(set(cpu))
            entries += len(cpu)
            jobs += count
            requested += count*stride(layer)
        print("PP routes",limit,w,entries,jobs,requested,flush=True)
    print("PP fingerprints",limit,ids.hexdigest(),placement.hexdigest(),flush=True)


def tail_turns(session, initial):
    ids = initial[:1551]
    resume = 0
    for limit in (128, 256, 512):
        lines, out = exchange(session.proc, ids, limit, None)
        log = session.frame()
        done, = [line.split() for line in lines if line.startswith(b"DONE ")]
        check(lines[-1].split()==done and int(done[1])==len(out) and
              int(done[2])==len(ids) and int(done[8])==resume and
              int(done[14])==len(ids)-resume, "tail turn cache")
        check((done[5]==b"length" and len(out)==limit) or
              (done[5]==b"stop" and 0<len(out)<=limit), "tail turn length")
        check(not re.search(rb"^ROW(SWEEP|UPLOAD|PPARENA) ",log,re.M), "unexpected sweep")
        tail_report(log, str(limit))
        if SHORT_ROUTES and resume:
            check(len(ids)-resume==65,"expected 64 PP rows and one decode input")
            short_pp_routes(log,limit,int(re.search(rb"^ROWTAIL [0689] ([0-9]+) ",log,re.M)[1]))
        clocks = re.findall(rb"^ROWPROCESS (pp|refill|gap|tg) (\d+) (\d+) (\d+) \d+ \d+$",log,re.M)
        check([v[0] for v in clocks]==[b"pp",b"refill",b"gap",b"tg"] and
              abs(sum(int(v[1]) for v in clocks[:2])/1000-float(done[3]))<1 and
              abs(int(clocks[3][1])/1000-float(done[4]))<1, "tail turn clocks")
        digest = hashlib.sha256(array.array("i",out).tobytes()).hexdigest()
        print("turn signature",limit,len(ids),resume,len(out),*done[5:8],digest,flush=True)
        if SHORT_SPLIT=="2":
            steps = [tuple(map(int,r)) for r in re.findall(rb"^ROWRECENT (\d+) (\d+) (\d+) ",log,re.M)]
            check([s[0] for s in steps]==list(range(1,len(steps)+1)) and
                  sum(s[1] for s in steps)==int(done[6]) and
                  sum(s[2] for s in steps)==int(done[7]),"policy coverage")
            print("policy",limit," ".join(f"{h}/{p}" for _,h,p in steps),flush=True)
        print("turn timing",limit,float(done[3]),float(done[4]),
              *(int(v[2])+int(v[3]) for v in clocks),flush=True)
        ids.extend(out)
        resume = len(ids)-1
        ids.extend(initial[1551:1615])


def short_layers(path):
    check(0<path.stat().st_size<2<<20,"layer trace size")
    records = path.read_bytes().splitlines()
    check(len(records)==267*40,"layer trace coverage")
    for window in range(267):
        data = []
        for layer in range(40):
            row = records[40*window+layer].split()
            check(len(row)==7 and int(row[0])==window and int(row[1])==layer and
                  1<=int(row[2])<=8 and all(re.fullmatch(rb"[0-9a-f]{16}",h) for h in row[3:]),
                  "layer trace shape")
            # CPU result storage can contain stale rows for GPU hits.
            data.append(row[2:6])
        widths,activations,ids,weights = zip(*data)
        check(len(set(widths))==1,"layer widths")
        print("layer inputs",window,int(widths[0]),
              *(hashlib.sha256(b"".join(fields)).hexdigest() for fields in (activations,ids,weights)))


def short_split_report(log):
    # The cumulative stage line follows ROWEND. Read the complete log
    # after QUIT so each stage is paired with the right request.
    size = os.fstat(log.fileno()).st_size
    check(0<size<64<<20, "stage log size")
    data = os.pread(log.fileno(),size,0)
    stages = re.findall(rb"^strata serve: stage 0: (\d+) windows; per window: wait for the GPU ([\d.]+) ms, "
                        rb"pool \+ plan ([\d.]+) ms, host staging ([\d.]+) ms, commit ([\d.]+) ms$",data,re.M)
    tg = re.findall(rb"^strata decode timing: (\d+) windows, .*?GPU-reach wait ([\d.]+) "
                    rb"\+ per-layer host ([\d.]+) \[.+?\] \+ stage ([\d.]+)\)",data,re.M)
    phases = re.findall(rb"^ROWPROCESS pp (\d+) (\d+) (\d+) (\d+) (\d+)$",data,re.M)
    check(len(stages)==len(tg)==len(phases)==3,"stage coverage")
    prev = (0,0.,0.,0.)
    for i,(whole,decode,pp) in enumerate(zip(stages,tg,phases)):
        w,d = int(whole[0]),int(decode[0])
        check(w-prev[0]-d==(194,8,8)[i] and d==(1,25,31)[i],"window coverage")
        totals = [w*float(v) for v in whole[1:4]]
        diff = [a-b-d*float(c) for a,b,c in zip(totals,prev[1:],decode[1:])]
        error = (w+prev[0])*.0005+d*.005
        check(all(-error<=v<=int(pp[0])/1000+error for v in diff),"component bounds")
        # Host staging can overlap the pool interval during PLE. Never
        # sum it into the two disjoint host wait and service intervals.
        other = int(pp[0])/1000-sum(diff[:2])
        check(other>=-2*error,"PP accounting")
        print("short split",i,*(int(v) for v in pp),*whole,*decode,
              *(round(v,4) for v in (*diff,other,error)),flush=True)
        prev = (w,*totals)


def short_time(session, arm, initial, bridge):
    outputs = []
    for i, rows in enumerate((1550, 513, 1024, 2048)):
        ids = initial[:rows+1]
        if i:
            ids[0] = 50017+i
        lines, out = exchange(session.proc, ids, 2, None)
        log = session.frame()
        done, = [line.split() for line in lines if line.startswith(b"DONE ")]
        check(lines[-1].split()==done and int(done[1])==len(out) and
              int(done[2])==int(done[14])==len(ids) and int(done[8])==0, "fresh short segment")
        check((len(out)==2 and done[5]==b"length") or
              (0<len(out)<=2 and done[5]==b"stop" and out[-1] in (248044,248046)), "termination")
        kind = b"layer" if rows>int(arm) else b"verify"
        check(re.findall(rb"^ROWREAD (\d+) (\d+) (\w+)$",log,re.M)==
              [(b"0",str(rows).encode(),kind)], "short routing")
        (loan, refill), = re.findall(rb"^Q4 prefill calls=.* slots=(\d+) capacity=\d+ refilled=(\d+)$",log,re.M)
        check(loan==refill and (int(loan)>0)==(kind==b"layer"), "short refill")
        if SHORT_BCS:
            short_bcs_report(log,rows,loan,session.bcs,i==0)
        elif BRIDGE:
            bridge_report(log,rows,bridge,loan)
        clocks = re.findall(rb"^ROWPROCESS (pp|refill|gap|tg) (\d+) (\d+) (\d+) \d+ \d+$",log,re.M)
        check([v[0] for v in clocks]==[b"pp",b"refill",b"gap",b"tg"] and
              abs(sum(int(v[1]) for v in clocks[:2])/1000-float(done[3]))<1, "PP clocks")
        cpu = sum(int(v[2])+int(v[3]) for v in clocks[:2])
        print("short timing",arm,rows,kind.decode(),float(done[3]),int(clocks[1][1]),cpu,
              int(loan),out,flush=True)
        outputs.append(out)
    return outputs


def assets():
    check(route.OVERLAY.parent==route.MODEL and digest(route.OVERLAY/"ready.json")==route.READY,
          "overlay")
    files = json.loads((route.OVERLAY/"ready.json").read_text())["files"]
    paths = route.assets(True)+[route.OVERLAY/p for p in files]+[route.OVERLAY/"ready.json"]
    baseline = route.stamp(paths)
    route.assets()
    for name,h in files.items():
        check(digest(route.OVERLAY/name)==h, name)
    return paths, baseline


def state_probe(paths,baseline,initial,root):
    # First verifier call follows the layer sweep, before consuming ID 2049.
    refs={"512/1024":"cc8aae658c0fb75fc0a4e176729815a96cf8a3b6d27c887f67b297aa5717fc2f",
          "512/512":"2a87894faed4011ca020dc513af592b96a4d3f1e6611ed908a586cfb7ee1bb1f"}
    rec=128*128*32
    size=rec+8192*3
    states=[]
    samples={}
    order=list(refs)
    for arm in (order+order[::-1] if DET or DENSE else order):
        sha=refs[arm]
        with tempfile.TemporaryDirectory(prefix="row-gdn-") as folder:
            work=Path(folder)
            out,state,layers,records=exercise(paths,baseline,initial[:2049],root,screen=arm,dump=work)
            observed=hashlib.sha256(records[0]).hexdigest()
            if DENSE:
                if DET:
                    check(observed=="ed89f7caf0fad6970a2909cd3c3766e04f3076c6bd1cb746d961148f20dcf0ba",
                          "native dense fixed BF16 reference")
            elif not DET:
                check(observed==sha,"state observer affected first LP")
            elif not DENSE:
                expected={"512/1024":"3dff63d81628163675413463f0f5efbc7784f33ebc0ab13e53795b62b0d0e9dc",
                          "512/512":"ed89f7caf0fad6970a2909cd3c3766e04f3076c6bd1cb746d961148f20dcf0ba"}
                check(observed==expected[arm],"fixed BF16 control")
            print("state output",arm,out,observed,flush=True)
            hashes=re.findall(r"^0 gdn (\d+) ([a-f0-9]{16})$",(work/"hashes").read_text(),re.M)
            check([int(i) for i,_ in hashes]==list(range(30)),"window zero")
            fields=[]
            for i,expected in hashes[:4]:
                raw=(work/f"before_gdn{i}.bin").read_bytes()
                check(len(raw)==size*4,"GDN dimensions")
                h=1469598103934665603
                for byte in raw:
                    h=((h^byte)*1099511628211)&0xffffffffffffffff
                check(f"{h:016x}"==expected,"GDN checksum")
                x=array.array("f",raw)
                check(len(x)==size and all(map(math.isfinite,x)),"GDN data")
                fields.append(x)
            trial=(out,state,layers,records,hashes,fields)
            check(samples.setdefault(arm,trial)==trial,"repeated state or distribution changed")
            if len(states)<2:
                states.append(fields)
            print("GDN first hashes",arm,hashes[:4],flush=True)
    for i,(x,y) in enumerate(zip(*states)):
        for name,region in (("recurrent",slice(None,rec)),("conv",slice(rec,None))):
            a,b=x[region],y[region]
            norm=math.hypot(*a)
            check(norm>0 and any(b),"empty state")
            diff=[abs(u-v) for u,v in zip(a,b)]
            print("GDN difference",i,name,sum(d>0 for d in diff),len(a),
                  max(diff),math.hypot(*diff)/norm,flush=True)
    left,right=(samples[k] for k in order)
    print("split metrics",divergence(*(distribution(r[3][0],r[0][0]) for r in (left,right))),
          "GDN mismatch ordinals",[i for i,(x,y) in enumerate(zip(left[4],right[4])) if x!=y],
          "same result",left==right,flush=True)
    print("ROW STATE PASS",flush=True)


def deep_turn(session,ids,path,saved,bridge):
    cut=len(ids)-4097
    if saved is None:
        check(bridge and not path.exists(),"prefix phase")
        prefix,_=turn(session,"prefix",ids[:cut],1,0,bridge=True)
        if BCS:
            check(prefix==[DEEP_PRIOR[len(ids)+16][0]],"original prefix ID")
        _,reply=session.read(b"SAVED",f"SAVE {path}")
        size=path.stat().st_size
        check(int(reply[1])==cut and 0<size==int(reply[2])<=14<<30,"deep snapshot")
        saved=size,digest(path)
        print("deep saved",cut,*saved,flush=True)
    check((path.stat().st_size,digest(path))==saved,"snapshot identity")
    _,reply=session.read(b"RESTORED",f"RESTORE {path}")
    check(list(map(int,reply[1:3]))==[cut,saved[0]],"deep restore")
    session.frame()
    return saved,turn(session,"direct tail" if bridge else "staged tail",ids,8,cut,bridge=bridge)


# Prior public G25 replay, docs/QWEN4_ARC.md at f50cddd3d2.
DEEP_PRIOR={
    32768:(357,[320,10977,279,10125,6297,579,35160,25165],
           b"6064aae8d451be85 22f18f22f6558303 7be8663ca5d6b0df 93b737b6c75c70aa c8f1d0da9fe3fe9a 579,35160"),
    262144:(6681,[198,1032,328,1929,697,765,7244,6251],
            b"d8e941dc2648c56e ab7c702b4f15a0b5 d9c808a29d0aab4a 1767a71b6a393910 987d13f5923cad35 765,7244"),
    1048576:(26,[198,320,19481,3559,424,369,264,3566],
             b"39f18961b32b3fe9 dbff3c76bb42a7cd b17b4bfd232e0502 21e7d0e9bb10eaf8 89ef0ef0659ba1ee 369,264"),
}


def deep_replay(paths,baseline):
    size=int(os.environ["STRATA_ROW_EXTENT"])
    signal.alarm({32768:1800,262144:5400,1048576:21600}[size])
    _,ids=next(route.prompts(True))
    ids[route.TURN]=101
    ids=ids[:size-16]
    check(len(ids)==size-16 and max(ids)<248045 and
          shutil.disk_usage(context.STATE).free>=24<<30,"deep fixture")
    print("deep input",size,hashlib.sha256(",".join(map(str,ids)).encode()).hexdigest(),flush=True)
    with tempfile.TemporaryDirectory(prefix="row-deep-",dir=context.STATE) as tmp:
        path=Path(tmp)/"prefix.bin"
        saved=expected=None
        for mode,on in (("warm",True),("fresh staged",False),("fresh direct",True)):
            print("deep worker",mode,flush=True)
            saved,value=exercise(paths,baseline,ids,None,bridge=on,snapshot=(path,saved))
            if expected is None:
                expected=value
            check(value==expected,"deep reply or state drift")
            if BCS:
                _,reply,state=DEEP_PRIOR[size]
                check(value[0]==reply and b" ".join(value[1][0])==state,"original deep target")
    print("ROW DEEP PASS",size,flush=True)


def run():
    if "STRATA_ROW_QSA_BUILD" in os.environ:
        check(ARENA=="replay" and REPLAY_WIDTH=="16384" and BCS and
              not (QK or QSA_DIR or TC or TAIL), "QSA build scope")
        from row_pp import qsa_build
        return qsa_build.build(sys.modules[__name__])
    if "STRATA_ROW_TAIL_BUILD" in os.environ:
        check(os.environ["STRATA_ROW_TAIL_BUILD"]=="1" and ARENA=="replay" and
              REPLAY_WIDTH=="16384" and BCS and not QK and not TC and
              not any(name in os.environ for name in ("STRATA_ROW_ROPE_BUILD","STRATA_ROW_TC_BUILD")),
              "tail build scope")
        from row_tg import index_tail
        return index_tail.build(sys.modules[__name__])
    if os.environ.get("STRATA_ROW_ROPE_BUILD") is not None:
        check(os.environ["STRATA_ROW_ROPE_BUILD"] in ("1","stage") and ARENA=="replay" and
              REPLAY_WIDTH=="16384" and BCS and not QK and not TC,"rope build scope")
        if os.environ["STRATA_ROW_ROPE_BUILD"]=="stage":
            from row_pp import rope_stage
            return rope_stage.build(sys.modules[__name__])
        from row_pp import rope_build
        return rope_build.build(sys.modules[__name__])
    verify()
    if os.environ.get("STRATA_ROW_TC_BUILD") is not None:
        check(ARENA=="replay" and REPLAY_WIDTH=="16384" and BCS and not QK, "TC build scope")
        from row_pp import tc_build
        return tc_build.build(sys.modules[__name__])
    if TEACHER in ("pin","answers","xmx","tc512"):
        from placement import regular
        from row_pp.teacher import answer_wire, ANSWER_SOURCE
        git(ROOT,"merge-base","--is-ancestor",ANSWER_SOURCE,sys.argv[1])
        route.assets()
        _,tok=regular(True)
        wire=answer_wire(tok,lambda ref:git(ROOT,"show",ref),check)
        verify()
        print("answer fixture",len(wire),hashlib.sha256(wire).hexdigest(),flush=True)
        if TEACHER=="pin":
            return
        from row_pp.teacher import ANSWER_SHA
        check(hashlib.sha256(wire).hexdigest()==ANSWER_SHA,"answer ID drift")
        answer_data=wire
    paths, baseline = assets()
    if ARENA=="deep":
        return deep_replay(paths,baseline)
    root = dict(route.prompts())["32768"]
    check(len(root)==32769,"STOP fixture including initial ID")
    initial = list(map(int,route.request().splitlines()[0].split()[-1].split(b",")))
    check(len(initial)==32769,"summary fixture")
    if QK:
        expected=None
        arms=("audit4","audit5","time4","time5","time5","time4")
        if BCS:
            arms=[phase+mode+"5" for phase,modes in (("audit","012"),("time","012210"))
                  for mode in modes]
        if QSA is not None:
            arms=[QSA+m+"25" for m in ("0123" if QSA=="audit" else "01233210")]
        if TC:
            arms=["audit"+a+"25" for a in "012"]+["time"+a+"25" for a in "012210"]
            layouts={}
        for arm in arms:
            print("QK arm",arm,flush=True)
            result=exercise(paths,baseline,initial,root,screen=arm)
            if TC:
                result,layout=result
                mode=arm[-3]
                print("TC layout",arm,layout,flush=True)
                check(layout==layouts.setdefault(mode,layout),"TC placement repeat")
                if mode=="0":
                    check(layout[0]==894 and layout[-1]==18027282432,"TC reference placement")
                elif mode=="1":
                    check(layout[0]<894 and layout[2]>layouts["0"][2],"TC larger reservation")
                else:
                    check(layout==layouts["1"],"TC matched reservation")
            out,state=result
            check(hashlib.sha256(",".join(map(str,out)).encode()).hexdigest()==
                  "e44d41050f9972d447ad548c4aab94026878859cee40218f742f72e70e2b139b","initial IDs")
            if arm.startswith("audit"):
                if QSA:
                    check(b" ".join(state[0])==(
                        b"6f122b8c1a897d4b dabdf1d8af8f8734 54ae5c1ddad0dbee "
                        b"2b74bc8d49f2bb33 77caa0664e514017 14520,4716"),"original tile state")
                if expected is None:
                    expected=state
                check(state==expected,"QK state")
        print("QK CHECKS PASS",flush=True)
        return
    if ARENA=="short_state":
        return state_probe(paths,baseline,initial,root)
    if TEACHER:
        wire=route.request()
        check(hashlib.sha256(wire).hexdigest()=="28c36909aa72d1221232be2e7a1e528f077760432937eaa93b97410e3985b16d"
              and initial==list(map(int,wire.splitlines()[0].split()[-1].split(b","))),"teacher fixture")
        if TEACHER in ("answers","xmx","tc512"):
            packet=bytearray(answer_data)
            for domain,tokens in json.loads(answer_data).items():
                layer_label = "512/512" if TEACHER=="tc512" else "512/1024"
                for label in ("2048",layer_label):
                    print("answer arm",domain,label,flush=True)
                    native = TEACHER=="xmx" and label!="2048"
                    anchors = XMX_ANCHORS.get(domain) if native else None
                    if TEACHER=="tc512" and label==layer_label:
                        anchors = TC512_ANCHORS.get(domain)
                    packet.extend(exercise(paths,baseline,tokens,root,screen=label,bridge=True,
                                           short_upload=2,native_dense=native,
                                           anchors=anchors))
        else:
            packet=bytearray(wire)
        if TEACHER=="1":
            for label in ("2048","512/1024"):
                packet.extend(exercise(paths,baseline,initial,root,screen=label,bridge=True,short_upload=2))
        verify()
        python=Path.home()/".local/share/strata-sycl/quality-venv/bin/python"
        check(digest(python)=="6aadb2fdb67d93edade833a074619e6be6b060d25ef47b0cebb6f0aa952bd410","python")
        env=dict(HOME=str(Path.home()),PATH="/usr/bin:/bin",LANG="C.UTF-8",
                 HF_HUB_OFFLINE="1",OPENBLAS_NUM_THREADS="1",NUMBA_NUM_THREADS="6",OMP_NUM_THREADS="6",
                 ROW_TEACHER_MODE="answers" if TEACHER in ("xmx","tc512") else TEACHER,ROW_PACKET_SHA=hashlib.sha256(packet).hexdigest())
        print("packet",env["ROW_PACKET_SHA"],flush=True)
        signal.alarm(0)
        subprocess.run([python,"-IB",HERE/"row_pp/teacher.py",sys.argv[1]],
                       env=env,input=bytes(packet),check=True,timeout=7200)
        verify()
        print("SHORT TEACHER PASS",flush=True)
        return
    if TAIL and ARENA=="short_time":
        exercise(paths,baseline,initial,root,screen="2048",bridge=True,short_upload=2)
        print("TAIL TURNS PASS",flush=True)
        return
    if SHORT_BCS:
        previous={}
        audit=ARENA=="short_dist"
        for threshold,mode in (("2048",2),("512",0),("512",2),("512",2),("512",0),("2048",2)):
            label="512/1024" if audit and threshold=="512" else threshold
            print("short route",label,mode,flush=True)
            result=exercise(paths,baseline,initial[:2049] if audit else initial,root,
                            screen=label,bridge=True,short_upload=mode)
            check(previous.setdefault(threshold,result)==result,"short output or transfer drift")
            if audit:
                expected={"2048":"430740cad30839fc967066435d53eaea2fa1e44fc904512e38d4ef7243c6398c",
                          "512":"cc8aae658c0fb75fc0a4e176729815a96cf8a3b6d27c887f67b297aa5717fc2f"}
                sha=hashlib.sha256(result[3][0]).hexdigest()
                print("short distribution",result[0],sha,flush=True)
                check(sha==expected[threshold],"historical distribution")
        if audit:
            print("short distance",divergence(*(distribution(r[3][0],r[0][0]) for r in previous.values())),
                  flush=True)
        print("SHORT BCS PASS",flush=True)
        return
    if ARENA=="short_dist":
        check(248045 not in initial[1:2050],"unexpected turn")
        results={}
        # Check units and direction against a small analytical pair.
        tiny = divergence(list(map(math.log,(0.5,0.5))),list(map(math.log,(0.25,0.75))))
        expected = (0.14384103622589045,0.13081203594113697,0.033822075568605205,0.25)
        check(max(abs(x-y) for x,y in zip(tiny,expected))<1e-12,"distribution self-check")
        target=initial[2049]
        order=("2048","512/1024","512/1024","2048") if DENSE else (
            "2048","512/1024","512/512","512/512","512/1024")
        for arm in order:
            result=exercise(paths,baseline,initial[:2049],root,screen=arm,
                            bridge=bool(DENSE and arm!="2048"),native_dense=bool(DENSE and arm!="2048"))
            out,state,layers,records=result
            check(results.setdefault(arm,result)==result,"LP or state repeatability")
            lp=distribution(records[0],out[0])
            if arm=="2048":
                check(out==[14,26189] and abs(lp[14]+1.886901)<6e-7,"verify control")
            elif DENSE:
                check(out==[14,26189] and hashlib.sha256(records[0]).hexdigest()==
                      "64c16e59880f2b00ab0eb04094ca18925e1db7d4cc91fc607d062a5a7c973b9b",
                      "staged vs direct native dense")
            elif arm=="512/1024":
                check(out==[381,1916] and abs(lp[381]+2.696030)<6e-7,"layer control")
            print("distribution",arm,out,"first LP",lp[14],lp[381],"next",target,lp[target],
                  hashlib.sha256(records[0]).hexdigest(),flush=True)
        pairs=[("2048","512/1024")]
        if not DENSE:
            pairs.extend([("2048","512/512"),("512/1024","512/512")])
        for left,right in pairs:
            a,b=results[left],results[right]
            dist=divergence(*(distribution(r[3][0],r[0][0]) for r in (a,b)))
            print("distance",left,right,dist,"GDN changed",
                  sum(x!=y for x,y in zip(a[2].split(),b[2].split())),flush=True)
        print("ROW DISTRIBUTION PASS",flush=True)
        return
    if BRIDGE and ARENA=="short":
        check(248045 not in initial[1:8193],"turn split")
        for rows in LAYOUTS:
            print("bridge rows",rows,flush=True)
            a,b = [exercise(paths,baseline,initial[:rows+1],root,screen="512",bridge=on)
                   for on in (False,True)]
            check(a==b,"bridge output or state drift")
        print("ROW BRIDGE PASS",flush=True)
        return
    if ARENA=="short_time":
        check(248045 not in initial[1:2050],"unexpected turn")
        previous={}
        for step,arm in enumerate(("2048","512","512","2048")):
            if DENSE:
                native=step in (1,2)
                print("native dense",native,flush=True)
                result=exercise(paths,baseline,initial,root,screen="512",bridge=True,native_dense=native)
                check(previous.setdefault(native,result)==result,"dense repeatability")
                continue
            on = bool(BRIDGE and step in (1,2))
            print("bridge enabled",on,flush=True)
            result=exercise(paths,baseline,initial,root,screen="512" if BRIDGE else arm,bridge=on)
            check(result[0]==[248044],"pilot output")
            check(previous.setdefault("512" if BRIDGE else arm,result)==result,"repeatability")
        print("ROW SHORT TIMING PASS",flush=True)
        return
    if ARENA=="short_lp":
        results={}
        for arm in ("2048","512","forced","512"):
            value=exercise(paths,baseline,initial[:2049],root,screen=arm)
            expected=results.get("2048" if arm=="forced" else arm)
            if expected is not None:
                check(value==expected,"same route repeatability")
            results[arm]=value
        print("ROW SHORT LP PASS",flush=True)
        return
    if ARENA=="short":
        check(248045 not in initial[1:2050],"unexpected turn")
        for rows in (512, 2049, 1550, 513, 1024, 2048):
            print("short rows",rows,flush=True)
            a,b = [exercise(paths, baseline, initial[:rows+1], root, screen=arm)
                   for arm in ("2048","512")]
            print("short parity",rows,a[0]==b[0],a[1]==b[1],flush=True)
            if rows in (512,2049):
                check(a==b,"unchanged route diverged")
        print("ROW SHORT PASS",flush=True)
        return
    if ARENA=="gdn":
        # Keep the only user header at index zero for the synthetic tails.
        check(248045 not in initial[1:6144],"unexpected turn")
        for n in (4098,4160,4161,6144,32769):
            control=exercise(paths,baseline,initial[:n],root,screen="gdn0")
            candidate=exercise(paths,baseline,initial[:n],root,screen="gdn2")
            check(control==candidate,("GDN output or state",n))
        print("ROW GDN PASS",flush=True)
        return
    if ARENA=="wide":
        control=exercise(paths,baseline,initial,root,screen="base")
        candidate=exercise(paths,baseline,initial,root,screen="wider")
        check(control==candidate,"window changed output or state")
        print("ROW WINDOW PASS",flush=True)
        return
    if ARENA=="screen":
        for length,label in ((8193,"direct"),(4097,"fallback")):
            control=exercise(paths,baseline,initial[:length],root,screen="staged")
            candidate=exercise(paths,baseline,initial[:length],root,screen=label)
            check(control==candidate,"arena changed output or state")
        print("ROW ARENA PASS",flush=True)
        return
    if os.environ.get("STRATA_ROW_SERVICE_SMOKE") == "1":
        control = exercise(paths,baseline,initial,root,False)
        check(control == exercise(paths,baseline,initial,root,True), "fingerprint changed output")
        print("ROW SMOKE PASS",flush=True)
        return
    recovered = exercise(paths,baseline,initial,root)
    reference = exercise(paths,baseline,None,root)
    check(recovered==reference,"post-STOP reply or target state")
    if BCS:
        check(b" ".join(recovered[1][0])==(
            b"761950b2fe61d27b 49e3a9bda47715a5 0f38f67878761fcd "
            b"20e80dd6ba319bbe d3d88308483a1918 476,47833"),"original checkpoint target")
    if REPLAY_WIDTH=="8192" or BCS:
        sha=hashlib.sha256(",".join(map(str,recovered[0])).encode()).hexdigest()
        check(sha=="0cab92d157ca5e1560baf66df5b1c358fb7a708f8b70903811fa34e43a0c5677",
              "original 1442-slot reply")
    print("ROW SERVICE PASS",flush=True)


def exercise(paths, baseline, initial, root, fingerprint=None,screen=None,bridge=False,dump=None,snapshot=None,native_dense=False,short_upload=None,anchors=None):
    args, child = options()
    if ARENA=="short_state":
        check(dump and not any(dump.iterdir()),"private state output")
        check("STRATA_SYCL_BF16_DET" not in child,"unexpected BF16 override")
        if DET:
            child["STRATA_SYCL_BF16_DET"]=DET
        child.update(STRATA_STATE_HASH_FILE=str(dump/"hashes"),STRATA_STATE_DUMP=str(dump/"before"))
    if TEACHER in ("xmx","tc512"):
        check("STRATA_PREFILL_BF16X2" not in child
              and "STRATA_SYCL_BF16_DET" not in child, "precision override")
    if DENSE or TEACHER in ("xmx","tc512"):
        check(not any(key.startswith("STRATA_DENSE_") for key in child),"dense override")
        if native_dense or ARENA=="short_state":
            child["STRATA_DENSE_XMX"]="1"
    if BRIDGE:
        bridge = bridge or ARENA=="replay"
        child["STRATA_ROW_PP_BRIDGE"]=str(int(bridge))
    if ARENA:
        child["STRATA_ROW_PP_ARENA"]="0" if screen=="staged" else "1"
    if ARENA in ("short_dist","short_state"):
        check(screen in ("2048","512/1024","512/512"),"distribution arm")
        args[args.index("--prefill")+1]=screen.split("/")[0]
        child.update(STRATA_QWEN4_LM_MAX_W="16384",STRATA_QWEN4_PREFILL_GDN="2",
                     STRATA_QWEN4_LM_SUBCHUNK="512" if screen=="512/512" else "2048")
    if ARENA in ("short","short_lp","short_time"):
        check(screen in ("512","2048","forced"),"short boundary")
        args[args.index("--prefill")+1]="512" if screen=="forced" else screen
        if screen=="forced":
            check("--short-read" not in args,"existing override")
            args.extend(["--short-read","2048"])
        child.update(STRATA_QWEN4_LM_MAX_W="16384",STRATA_QWEN4_PREFILL_GDN="2")
    if BCS and not QK:
        check(child["STRATA_QWEN4_PREFILL_QSA"]=="4" and
              not any(k in child for k in ("STRATA_ROW_UPLOAD","STRATA_ROW_FIRST","STRATA_ROW_PP_BCS")),
              "replay settings")
        child.update(STRATA_ROW_PP_BCS="2",STRATA_QWEN4_PREFILL_QSA="5",STRATA_QWEN4_QSA_REPORT="1")
        if SHORT_BCS:
            check(short_upload in (0,2),"short transfer mode")
            child["STRATA_ROW_PP_BCS"]=str(short_upload)
    if QK:
        check(child["STRATA_QWEN4_PREFILL_QSA"]=="4","original QSA")
        if QSA:
            child["STRATA_ROW_QSA_TILE"]=screen[-3]+("a" if QSA=="audit" else "")
            check(child.get("STRATA_ROW_PLANES")=="7","base planes")
        if BCS:
            check(screen[-2] in "012" and screen[-1]=="5" and
                  not any(k in child for k in ("STRATA_ROW_UPLOAD","STRATA_ROW_FIRST","STRATA_ROW_PP_BCS")),
                  "BCS controls")
            child["STRATA_ROW_PP_BCS"]=screen[-2]
        child.update(STRATA_QWEN4_PREFILL_QSA=screen[-1],STRATA_QWEN4_QSA_REPORT="1")
    if TC:
        check(screen[-3] in "012" and not any(k in child for k in
              ("STRATA_ROW_MATCH_GEMM","STRATA_ROW_MATCH_PLE","STRATA_ROW_MATCH_LOAN",
               "STRATA_ROW_GATE","STRATA_ROW_PP_PARTITIONS")) and
              child.get("STRATA_QWEN4_LM_SUBCHUNK")=="2048", "TC overrides")
        child["STRATA_QWEN4_LM_SUBCHUNK"]="2048" if screen[-3]=="0" else "4096"
        if screen[-3]=="1":
            child["STRATA_ROW_MATCH_LOAN"]="1"
        if screen[-3]=="2":
            child.update(STRATA_ROW_MATCH_GEMM="1",STRATA_ROW_MATCH_PLE="1")
        if screen.startswith("audit"):
            child["STRATA_ROW_PP_PARTITIONS"]="1"
    if TEACHER or ARENA=="short_time" or (QK and screen.startswith("time")):
        for name in ("STRATA_ROW_CHECK_COPY","STRATA_QWEN4_RES_CHECK","STRATA_ROW_CHECK_POLICY",
                     "STRATA_QWEN4_DECODE_ROUTES","STRATA_STATE_HASH","STRATA_STATE_HASH_GDN",
                     "STRATA_TRACE","STRATA_QWEN4_DECODE_WINDOWS","UR_ENABLE_LAYERS","STRATA_DOORBELL_CHECK"):
            del child[name]
    if ARENA=="gdn":
        child["STRATA_QWEN4_PREFILL_GDN"]={"gdn0":"0","gdn2":"2"}[screen]
        check(not any(k in child for k in ("STRATA_GDN_REC_HEADS","STRATA_QWEN4_PREFILL_PROBE")),
              "GDN override")
    if screen in ("wider","gdn0","gdn2"):
        child["STRATA_QWEN4_LM_MAX_W"]="16384"
    if fingerprint is None:
        # Ordinary four-cell KV page hashing alone can exceed 60 s at 32K.
        child["STRATA_WATCHDOG_S"] = "150"
        if ARENA=="deep":
            # Public workers fingerprint KV one page/head at a time. Keep
            # the total deadline and the same hashes even at deep positions.
            child["STRATA_WATCHDOG_S"] = {"32768":"150","262144":"780","1048576":"3120"}[
                os.environ["STRATA_ROW_EXTENT"]]
    if SHORT_SPLIT:
        child.update(STRATA_SPLIT_TIMING="1",STRATA_DECODE_TIMING="1")
    if SHORT_ROUTES:
        child["STRATA_QWEN4_DECODE_ROUTES"]="1"
    if fingerprint is False:
        del child["STRATA_STATE_HASH"], child["STRATA_STATE_HASH_GDN"]
    verify()
    check(route.stamp(paths)==baseline,"assets")
    check(int(re.search(r"MemAvailable:\s+(\d+)",Path("/proc/meminfo").read_text())[1])>=62*1024**2,"RAM")
    with tempfile.TemporaryFile() as log, tempfile.TemporaryDirectory() as scratch:
        if SHORT_SPLIT=="2":
            layers = Path(scratch)/"layers"
            child.update(STRATA_LAYER_HASH_FILE=str(layers), STRATA_DOORBELL_CHECK="1",
                         STRATA_ROW_CHECK_POLICY="1")
        proc = subprocess.Popen(args,env=child,cwd=SOURCE/"terminal",stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,stderr=log)
        try:
            session = context.Session(proc,log)
            if SHORT_BCS:
                session.bcs=short_upload
            _, ready = session.read(b"READY")
            boot = session.frame()
            check(ready[1:]==[b"1048576",b"stop"] and b"Qwen4 serial decode budget 3" in boot
                  and b"DFlash2 drafter on" in boot and b"KV streaming: 20480 of 1048576 cells" in boot
                  and b"PLE table locked in RAM" in boot,"placement")
            free = int(re.search(rb"(\d+) MiB of VRAM free with everything loaded",boot)[1])
            check(free>=512,"VRAM")
            print("ready",ready,free,flush=True)
            if DENSE or TEACHER in ("xmx","tc512"):
                env=Path(f"/proc/{proc.pid}/environ").read_bytes().split(b"\0")
                check((b"STRATA_DENSE_XMX=1" in env)==(native_dense or ARENA=="short_state"),
                      "native dense selection")
                if TEACHER in ("xmx","tc512"):
                    key=b"STRATA_PREFILL_BF16X2="
                    check([v for v in env if v.startswith(key)]==[],
                          "residual selection")
            if REPLAY_WIDTH:
                from row_pp.residency import ColdProfile, audit_admission
                audit_admission(ColdProfile(SOURCE/"terminal/data/qwen4_strp_ranks.bin"),1984,boot)
            if ARENA=="gdn":
                env=Path(f"/proc/{proc.pid}/environ").read_bytes().split(b"\0")
                check(("STRATA_QWEN4_PREFILL_GDN="+screen[-1]).encode() in env,"GDN selection")
            if QK:
                session.qk=int(screen[-1])
                session.tile=child.get("STRATA_ROW_QSA_TILE")
                if TC:
                    session.tc=screen[-3]
                    session.audit=screen.startswith("audit")
                if BCS:
                    session.bcs=int(screen[-2])
                if screen.startswith("audit"):
                    result=turn(session,"initial",initial,128,0,bridge=True)
                else:
                    result=qk_time(session,initial)
                if TC:
                    result=(result,session.layout)
            elif ARENA=="deep":
                result=deep_turn(session,initial,*snapshot,bridge)
            elif TEACHER:
                result=short_predictions(session,screen,initial,anchors)
            elif TAIL and ARENA=="short_time":
                check(free>=1152, "tail admission")
                result=graph_memory(session,initial) if GRAPH_MEMORY else tail_turns(session,initial)
            elif ARENA=="short_time":
                result=short_time(session,screen,initial,bridge)
            elif screen:
                result=turn(session,screen,initial,2,0,bridge=bridge)
            elif fingerprint is not None:
                lines, result = exchange(proc, initial[:4097], 2, None)
                frame = session.frame()
                check(lines[-1].startswith(b"DONE 2 4097 ") and len(result)==2,"smoke extent")
                check(frame.count(b"STATE_HASH L=4098 ")==int(fingerprint),"smoke hash")
            else:
                if initial is not None:
                    out, _ = turn(session,"initial",initial,256 if TAIL_MODE in ("0","6","8","9") else 128,0)
                    more = initial+out+root[8193:12289 if BRIDGE else 16385]
                    turn(session,"continuation",more,512,len(initial)+len(out)-1,"decode")
                    tail=root[1:16385] if REPLAY_WIDTH=="16384" else []
                    turn(session,"interrupted",[50017]+root[1:]+tail,8,0,"prefill")
                # Diverge immediately after the periodic checkpoint. Never allow
                # the interrupted request's later positions to count as reusable.
                branch = [50017]+root[1:16384]+[50018]+root[16385:24577]
                check(root[16384]!=branch[16384],"fixture branch")
                result = turn(session,"recovery" if initial else "reference",branch,8,16384 if initial else 0)
            proc.stdin.write(b"QUIT\n")
            proc.stdin.flush()
            check(proc.wait(timeout=60)==0,"exit")
            session.frame()
            if SHORT_SPLIT:
                short_split_report(log)
                if SHORT_SPLIT=="2":
                    short_layers(layers)
        except BaseException:
            print(os.pread(log.fileno(),4096,max(0,log.tell()-4096)),flush=True)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    verify()
    check(route.stamp(paths)==baseline,"assets")
    return result


if __name__=="__main__":
    def expired(*_):
        raise TimeoutError("row service")
    with LOCK.open("r") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        signal.signal(signal.SIGALRM,expired)
        signal.alarm(5400 if TEACHER in ("answers","xmx","tc512") else 1800)
        run()
