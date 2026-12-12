"""Isolate the first-occurrence lookup and ordered output loops from Niko's SYCL plan."""
from pathlib import Path
import sys

src = Path(sys.argv[1]).read_text()
start = src.index("            first_of[i] = i;", src.index("void expert_pool_dispatch_multi("))
find = src[start:src.index("            if (first_of[i] == i)", start)]
start = src.index("            for (int64_t i = i0; i < n; ++i)", start)
emit = src[start:src.index("            ++groups;", start)]
assert find.count("ids[j] == ids[i]") == 1 and emit.count("first_of[i] == i0") == 2
print(Path(__file__).with_suffix(".cpp").read_text().replace("// ORIGINAL FIND", find).replace("// ORIGINAL EMIT", emit))
