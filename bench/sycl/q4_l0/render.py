"""Generate the prefill-only router experiment against the pinned G8 tree."""
import difflib
import hashlib
from pathlib import Path
import subprocess
import sys
from textwrap import indent

BASE = "3c18849d1ec6a9d737c05a691b0f339f502da6e5"
SOURCE = "587a88bea891b8c7be154c7d43df4339d6fe525f7be084171f387de290660a6a"
PREFIX = "engine/sycl/src/prefill/"


def generate(root):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)

    if (git("rev-parse", "HEAD").strip().decode() != BASE or git("ls-files", "--others")
            or hashlib.sha256(git("diff", "--no-ext-diff", "--binary", "HEAD")).hexdigest() != SOURCE):
        raise ValueError("expected G8 sources")

    path = PREFIX + "prefill.cpp"
    before = (root / path).read_text()
    header = "qwen4_prefill_rows.hpp"
    after = before.replace('#include "strata/sycl_queue.hpp"',
                           f'#include "strata/sycl_queue.hpp"\n#include "{header}"', 1)
    a = after.index("    static const int prefill_id_mode")
    after = after[:a] + """    static const int prefill_rows_mode = [] {
        const char* v = std::getenv("STRATA_QWEN4_PREFILL_ROWS");
        if (!v) return 0;
        return v[0] >= '0' && v[0] <= '2' && !v[1] ? int(v[0] - '0') : -1;
    }();
    if (prefill_rows_mode < 0) {
        err = "prefill (qwen4 layer-major): invalid row mode";
        return false;
    }
""" + after[a:]
    start = after.index("        auto lm_experts =")
    a = after.index("            if (DPCT_CHECK_ERROR", start)
    b = after.index("            // The routing wait", a)
    c = after.index("            if (ledger) ledger->routes", b)
    d = after.index("            std::vector<int32_t> cnt", c)
    e = after.index("            for (int64_t i", d)
    f = after.index("            for (int32_t e", e)
    g = after.index("            std::vector<int32_t> fill", f)
    h = after.index("            std::vector<int32_t> uniq", g)
    # Diagnostics and callbacks retain the complete host routing table.
    after = after[:a] + after[d:e] + """            const bool gpu_rows = prefill_rows_mode == 2 && NEr == 256 && K == 8 &&
                W_mw >= 32 && W_mw <= 65536 && !ledger && !projections && !on_routes;
            const bool bank_rows = gpu_rows || prefill_rows_mode == 1;
            if (gpu_rows) {
                // The first gather overwrites Xs only after the in-order copies finish.
                try {
                    if (audit_prefill_ids) {
                        m.cs->memcpy(m.lm.row_tok_host, m.lm.ids_bank, size_t(rows) * sizeof(int32_t));
                        m.cs->memcpy(m.lm.row_w_host, m.lm.w_bank, size_t(rows) * sizeof(float));
                    }
                    strata::qwen4_prefill_rows::prefill_reuse_bank(*m.cs, int(rows),
                        m.lm.ids_bank, m.lm.w_bank, m.Xs, size_t(max_exp_rows) * N * sizeof(uint16_t),
                        m.lm.ids_host);
                } catch (const std::exception& ex) {
                    err = std::string("prefill (qwen4 layer-major): routing: ") + ex.what();
                    return false;
                }
                if (!restore.queues.compute_ready()) {
                    err = "prefill (qwen4 layer-major): asynchronous routing failure";
                    return false;
                }
                std::copy_n(m.lm.ids_host, NEr, cnt.begin());
            } else {
""" + indent(after[a:b], "    ") + "            }\n" + after[b:c] + """            if (!gpu_rows) {
""" + indent(after[c:d] + after[e:f], "    ") + "            }\n" + after[f:g] + """            if (gpu_rows && audit_prefill_ids) {
                m.cs->memcpy(m.lm.ids_host, m.lm.ids_bank, size_t(rows) * sizeof(int32_t));
                m.cs->memcpy(m.lm.w_host, m.lm.w_bank, size_t(rows) * sizeof(float));
                if (!restore.queues.compute_ready()) {
                    err = "prefill (qwen4 layer-major): row audit download failed";
                    return false;
                }
                auto next = off;
                for (int64_t i = 0; i < rows; ++i) {
                    const int32_t e = m.lm.row_tok_host[i];
                    if (e < 0 || e >= NEr || next[e] >= off[e+1]) {
                        err = "prefill (qwen4 layer-major): row audit count mismatch";
                        return false;
                    }
                    const int32_t p = next[e]++;
                    if (m.lm.ids_host[p] != i / K ||
                        std::memcmp(m.lm.w_host + p, m.lm.row_w_host + i, sizeof(float))) {
                        err = "prefill (qwen4 layer-major): row audit token or weight mismatch";
                        return false;
                    }
                }
            }
            if (prefill_rows_mode && (l == 0 || audit_prefill_ids))
                std::fprintf(stderr, "Q4 prefill rows mode=%d selected=%d layer=%lld rows=%lld audited=%d\\n",
                    prefill_rows_mode, gpu_rows ? 2 : int(bank_rows), (long long) l,
                    (long long) rows, int(gpu_rows && audit_prefill_ids));
            if (!gpu_rows) {
""" + indent(after[g:h].rstrip(), "    ") + """
                if (bank_rows) {
                    m.cs->memcpy(m.lm.ids_bank, m.lm.row_tok_host, size_t(rows) * sizeof(int32_t));
                    m.cs->memcpy(m.lm.w_bank, m.lm.row_w_host, size_t(rows) * sizeof(float));
                }
            }

""" + after[h:]
    a = after.index("                if (DPCT_CHECK_ERROR(m.cs->memcpy(m.lm.dev_tok", start)
    b = after.index("                gather_rows16(", a)
    c = after.index("            if (reusable >= 0", b)
    upload = after[a:b].replace("if (DPCT", "if (!bank_rows && (DPCT").replace("!= 0) {", "!= 0)) {")
    section = after[b:c].replace("m.lm.dev_tok", "row_ids").replace("m.lm.dev_w", "row_weights")
    if section.count("row_ids") != 3 or section.count("row_weights") != 2:
        raise ValueError("unexpected row consumers")
    after = after[:a] + upload + """                auto* row_ids = bank_rows ? m.lm.ids_bank + gp.r0 : m.lm.dev_tok;
                auto* row_weights = bank_rows ? m.lm.w_bank + gp.r0 : m.lm.dev_w;
""" + section + after[c:]
    patch = list(difflib.unified_diff(before.splitlines(True), after.splitlines(True), "a/"+path, "b/"+path))
    code = Path(__file__).with_name("group.hpp").read_text()
    patch.extend(difflib.unified_diff([], code.splitlines(True), "/dev/null", "b/"+PREFIX+header))
    return "".join("\n" if line == " \n" else line for line in patch)


if __name__ == "__main__":
    sys.stdout.write(generate(Path(sys.argv[1])))
