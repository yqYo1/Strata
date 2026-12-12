"""Generate one isolated pool TU from the pinned Niko source for a CPU-only comparison."""
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_text()


def swap(old, new):
    global source
    if source.count(old) != 1:
        raise ValueError(old)
    source = source.replace(old, new)


# Changed only between synchronous calls by the single fixture driver.
source = "extern int decode_mode;\nextern int decode_batches;\n" + source
swap('            dep_nb_ = nb;', '            ++decode_batches;\n            dep_nb_ = nb;')
swap('dep_[(size_t) e].gu_left.fetch_sub(1, std::memory_order_release);',
     '''auto& ready = dep_[(size_t) e];
        if (decode_mode & 1) {
            // Acquire earlier producers before reading the complete activation.
            if (ready.gu_left.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                for (int t = 0; t < mjobs_[e].nt; ++t)
                    native_quant_h(f, sb.ff[t], sb.hq[t]);
                ready.quant.store(2, std::memory_order_release);
            }
        } else ready.gu_left.fetch_sub(1, std::memory_order_release);''')
swap('const int e = j / dep_k_dn_, p = j % dep_k_dn_;',
     '''const bool stripe = (decode_mode & 2) != 0;
    const int e = stripe ? j % dep_nb_ : j / dep_k_dn_;
    const int p = stripe ? j / dep_nb_ : j % dep_k_dn_;''')
swap('if (d.quant.compare_exchange_strong(expect, 1, std::memory_order_acquire))',
     'if (!(decode_mode & 1) && d.quant.compare_exchange_strong(expect, 1, std::memory_order_acquire))')
sys.stdout.write(source)
