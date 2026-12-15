# Isolated 5600X and B570 expert arithmetic

After the calibrated quality screen, run
`timeout 1200 /usr/bin/python3 -IB bench/sycl/expert_int8/screen.py $(git rev-parse HEAD)`
from the committed checkout. This is a hardware comparison of a dot
primitive, independent of any decision to advance a particular encoder.
No candidate that failed the same-Engram quality screen can advance to
model speed testing. Keep ordinary, unified and G8 engine generations
untouched. Only this trial consumes the temporary standalone component.
Retire it after checking the original sources, recipe and final executable.
Stop on any changed input, compile error, nonzero exit, unexpected diagnostic,
new GPU fault, numerical failure or ineligible sample. Record failures before
a new plan. The controller pins oneAPI 2026.2, hardware settings and tools.

The 4097-token Q4_K diagnostic in docs/QWEN4_ARC.md incurred 10.04 GB
of FP16 stores. Test whether register expansion is competitive including
metadata reads and signed compensation. The measured 42.27 GB/s host
read reference for three workers cannot predict one-core arithmetic.
Independently test one thread with a reusable matrix and a working set
larger than L3. No production dispatcher, activation quantization, packing,
transfers, cache admission, SwiGLU, threading or service claims.

Original kernels and fixtures. CPU control links Strata's MIT
kq256_rows implementation and bundled ggml types. GPU uses the oneAPI
ESIMD XMX interface. Both widths use 1048576 weights per matrix,
nonconstant deterministic signed inputs in [-127,127] and all nibble
values. Each measured matrix is exactly representable in both controls
and candidate by tying four adjacent gains. Also require independent
groups and paired tail gains in distinct correctness fixtures.
Validate every output with a scalar integer sum, absolute error at most
0.002 CPU and 0.0625 GPU allowing for float reductions, before timing
and after each batch. Integer products with unscaled activations and
weights divided by 64 keep half inputs exactly representable.

CPU runs K=2048 and 512, M=1 and 4, one or 128 matrices. Compare
0 Q4_K x Q8_K and 1 packed nibbles with one staged gain byte per 8
and one FP32 scale per row. Expand gains and reorder activation halves
once outside the loop. Include that extra memory in runtime accounting.
GPU uses 16 matrices and 8 or 32 tokens per matrix, 8x16 output
tiles. Compare 0 prearranged affine Q4 with two FP32 metadata fields
per 32 and activation sums, 1 packed nibbles and grouped nibble gains,
2 expanded INT8 and 3 FP16 XMX. The last two controls isolate expansion
and bandwidth costs. GPU output is in units of the activation scale,
common to all arms. No original GPU Q4_K kernel timing inferred from 0.

Smoke with UR validation, one matrix and no timing. Then two separate
processes, each with one warmup per mode. CPU 0 1 1 0 then reverse labels,
GPU 0 1 2 3 3 2 1 0 then reverse labels. CPU batch 256 or 2 sweeps
respectively, GPU 128 submissions followed by one wait. Require 1000
clock calls under 1 ms and every timed batch at least 1 ms. Report
individual microseconds per sweep. An arm merits further work at a shape
when its mean beats control 0 in both orders. Confirm any component win
against the dispatched path, including staging and real shape frequencies,
before attributing an inference gain. Keep prefill and decode separate.

For CPU-eligible nonresident jobs require exact cross-device equality.
Run a separate smoke comparison on the very same packed bytes, independent
gains (paired at the tail), A8 inputs, nonuniform FP16 row scales widened
to FP32 and FP32 token scales. Compare AVX2 widths 1 and 4 and XMX width 8
for every signed 32-bit dot and the bits of (float(dot)*row)*token.
Require zero mismatches on both widths. The activation packet is an input.
Testing FP32 to A8 conversion, SiLU, router weighting and the complete
expert handoff across placements is still required before adoption.

At 5200196025 the verification process could not select a GPU and
exited by SIGABRT before dispatch, with no timing. No fresh kernel
fault. Retired 306288-byte component 8b32d0a8a36aea67 and two objects
after comparing the original recipe, sources, hashes and ownership.
Repeat the entire plan with oneAPI UMF 1.2 in the library path as in
build_native16_control.py. Keep all arithmetic and gates unchanged.

## M32 reuse follow-up

The first command at 3b8852e529 failed K2048 M32. Repeat only this
GPU shape and the corresponding CPU parity smoke. Same controller and
retirement rule, same 16 matrices, warmups and limits. Compare 0 and 1
with 4 (two M8 tiles per expansion) and 5 (four tiles per expansion).
Require exact AVX2 raw and scaled outputs on 32 tokens for all three
group variants before timing. Each fresh process measures three mirrored
cycles of 0 1 4 5 5 4 1 0, rotating by four places in process two.
Use 512 submissions per batch. Require lower means versus both 0 and
1 in both processes to advance a reuse variant. Preserve the earlier
outcome. This isolates a prefill change only.

## Equal reuse comparison

Repeat the preceding plan with K2048 M32 modes 6 and 7, affine
reusing 2 and 4 tiles. Use 0 1 6 4 7 5 then mirror these six,
three cycles, rotate by six in reverse. Repeat M8 with 0 1 1 0
and rotation by two. Same 512 launches, parity smoke, safety and
retirement. Compare each matched pair in both processes and compare
the fastest mean per format in each. Require lower means in both
processes for a win. No service or production kernel claim.

## Real row parity

After the timing screen run only smoke with the same controller, adding
correct FP32 division on BMG. Use the verified 581f21cd held-out teacher
sample from bf16_slices.py and the first 512 up rows in selection order
across experts. These are pooled rows, not a complete expert. Exercise the
same row encoder with uniform importance, then recover legal gains including
the shared tail and verify exact code reconstruction. The diagnostic stream
stays in memory. Pin the calibration quality venv, generator, source digest
and seed 570. Require every A8 code, FP32 scale, signed dot and FP32 result
to match NumPy with separate host and device packet preparation and AVX2
widths 1 and 4 and mode 5. Cover zeros, ties, tiny values and an outlier.
No speed claim for this diagnostic. The controller at c96a752b96 remains
the reproducible timing command. Retire this build after verification.

## Three integer decoders

Use the pooled up rows above with encode_path modes 0 (plain), 1
(two-state) and 2 (fixed half offset). Verify the same exact parity
conditions for all modes including shared tails. Require clean UR smoke,
then two fresh processes. Order 012210 twice and 210012 twice, no UR
observer. Verify all outputs before and after timed batches. Stop on
error or under 1 ms per batch. Keep individual times. Compare to plain
by process mean, requiring both orders faster for a speed win. A slower
decoder can still inform the cost of meeting the quality gate.

AVX2 single-thread hot M1 and M4 include A8 rearrangement and sum
preparation, 256 repeats each. CPU runtime metadata uses one byte per
eight weights, including any correction. Arc M32 uses four M8 DPAS tiles
per unpack, 16 copies at separate addresses, 512 submissions including
completion of the batch. K2048 N512. Exclude activation quantization,
static weight packing, GPU input tiling and uploads. No inference
adoption or dispatch conclusions. Retire the build after verification.

## GPU offset cost

Repeat the preceding smoke and GPU timing with 012345678 then its
mirror, twice. Rotate by nine for the second process. CPU parity only.
Same packet and gates. Odd arms use path, even nonzero arms offset.
Compare 3/4 against 1/2 for precomputed metadata, 7/8 against 1/2
for unsigned MAD then XOR and 5/6 against both constituent variants
and 1/2 for their combination. Compare each with plain 0 separately.
Preserve the original mode definitions for 0 to 2. Runtime expansion
costs 0.5 extra bits per weight in the GPU copy only and must justify
its placement cost separately. Time active allocations only, excluding
all static setup. Keep the same 512-launch duration and verification.
