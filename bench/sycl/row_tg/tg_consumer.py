"""Derive a second TG-only worker from the measured private row service."""


def render(source):
    def edit(text, start, end, replacement):
        assert text.count(start) == text.count(end) == 1
        i = text.index(start)
        j = text.index(end, i)
        return text[:i] + replacement + text[j:]

    assert source.count("struct Task {") == 1 and source.rstrip().endswith("\n}")
    body = source[source.index("struct Task {"):]
    body = edit(body, "            float x[4096]", "            decode::prepared_expert<2,Format>", """\
            float y[4096];
            decode::Input<2> input;
            read_rows(j,i,b.layer,input);
""")
    body = edit(body, "        if(i<task.end) decode::expert", "    } catch(...) { b.failed.store", """\
        if(i<task.end) {
            decode::Input<1> input;
            read_rows(j,i,b.layer,input);
            decode::prepared_expert<1,Format>(blob,b.layer,rotations,input,{j.out[i],2048},w);
        }
""")
    body = edit(body, "            decode::decode_prepare(2048,", "        decode::project_rows<N>(gate,", """\
            receive(j.nact[t+r],w.a+r*2048,w.step[r]);
""")
    assert "decode::prepare(" not in body and body.count("decode::decode_prepare(") == 1
    return source + '\nnamespace row_engine::tg_a8 {\n#include "tg_receive.inc"\n' + body
