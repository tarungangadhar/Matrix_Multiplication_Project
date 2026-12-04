# Matrix multiplication

## Setup

Open this folder in VS Code and use its terminal. Requires Python 3.9 or newer and Clang or GCC with C++17 support.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 run.py test
```

The C++ program builds automatically on the first command. If a compiler is missing on macOS, run `xcode-select --install`, finish the installation, and retry. Matplotlib is needed only for the evaluation charts.

## Run

Interactive input, with another input requested after each product:

```bash
python3 run.py interactive
```

Enter `n`, then the `n` rows of A and the `n` rows of B. Enter `q` at the size prompt to quit.

File input:

```bash
python3 run.py file samples/input4.txt
```

All five implementations run by default, and their products are compared. For `n <= 8`, the output displays `C = A x B`. Larger products are written to `results/product.txt`, with exactly `n` rows and no header.

```bash
python3 run.py file samples/input9.txt --output results/product9.txt
python3 run.py file samples/input4.txt --method strassen
python3 run.py file samples/input4.txt --method hybrid --cutoff 2
```

The input file has `2n + 1` lines. The first line contains `n`; each remaining line contains `n` positive integers. Sizes do not have to be powers of two. The assignment's example is in `samples/input4.txt`.

## Tables and charts

```bash
python3 run.py evaluate --open
```

This generates both performance evaluations, both extensions, all three arbitrary-size families, hybrid cutoff tuning, and the correctness examples for `n = 3, 5, 7, 9`. Open `results/index.html` to view everything together. Each algorithm also has a four-column operation-count CSV and a running-time CSV. Each comparison chart is saved as PNG and PDF.

The default grows through powers of two until the next size is projected to exceed a 3-second multiplication budget or a conservative 512 MiB working-memory budget. The largest completed size and stopping reason are recorded. This is a practical test limit, not an absolute hardware maximum. The arbitrary-size families stop at the same maximum dimension; all their members within that limit are tested.

To choose a fixed range, or allow larger automatic tests:

```bash
python3 run.py evaluate --max-power 8 --open
python3 run.py evaluate --limit-seconds 20 --memory-mb 1024 --open
```

`--max-power 8` means `n = 1, 2, 4, ..., 256`. Explicit ranges still respect the memory budget. A quick check is `--max-power 4 --min-ms 10 --trials 2`. Larger pure Strassen runs can take time because they recurse down to individual entries.

Timing uses a steady wall clock. Small cases repeat until each trial reaches at least 40 ms. Each trial time is divided by its repetition count, and the median of three trial averages is reported. Input creation, validation, operation counters, output, and charts are outside the timed section. Matrix allocation, padding, splitting, recombination, overflow checks, and result destruction are inside it. Raw trial times and repetition counts are saved in `measurements.json`.

`example_results/index.html` contains one completed run. Generate `results/` on your own machine for the final measurements.

## Animation

Run separately:

```bash
python3 run.py animate
```

The browser opens a self-contained animation. Choose direct multiplication, either Strassen padding method, or either hybrid. Use Play/Pause, Next, Back, Restart, the timeline, and the speed control. Each step displays the operands, partial result, arithmetic operation, recursion depth, and operation counters.

```bash
python3 run.py animate --size 4
python3 run.py animate --input samples/input3.txt --cutoff 2
```

Animation sizes are limited to 1 through 8. The trace is recorded by the C++ algorithms. The playback clock and the separately measured kernel time are shown independently. If the browser does not open, open `results/animation/index.html` manually. No server or internet connection is required.

`example_animation.html` is a ready-to-open example using 3 × 3 matrices.

## Algorithms and counts

| Method | Behavior |
| --- | --- |
| `direct` | Three loops; assign the first product, then add subsequent products. |
| `strassen` | Pad once to the next power of two; use seven recursive products down to size 1. |
| `recursive` | Split even sizes; add one zero row and column at each odd recursive size. |
| `hybrid` | Pad once; switch to the direct algorithm at the cutoff. |
| `hybrid-recursive` | Pad odd recursive levels; switch to direct at the cutoff. |

Zero padding is removed from the returned product. No zero-valued arithmetic is skipped. Values and intermediate results use signed 64-bit integers. An intermediate overflow produces an error instead of a wrapped result, even if the final mathematical answer would fit. The cutoff must be a positive power of two.

Let `A(n)` count scalar additions/subtractions and `M(n)` count scalar multiplications. Index calculations, comparisons, allocations, copies, and counter increments are not included.

| Algorithm | Additions/subtractions | Multiplications |
| --- | --- | --- |
| Direct | `n²(n − 1)` | `n³` |
| Strassen, `n = 2^k` | `6(7^k − 4^k)` | `7^k` |
| Hybrid, `n = b × 2^L` | `7^L b²(b − 1) + 6b²(7^L − 4^L)` | `7^L b³` |

For `n <= b`, the hybrid uses the direct formulas. Full padding uses the padded dimension. Odd-level padding uses `s = ceil(n/2)`, `A(n) = 7A(s) + 18s²`, and `M(n) = 7M(s)`, with the direct base case. All table counts are collected during actual execution and checked against these formulas/recurrences.

The total-operation crossover for pure Strassen is between 512 and 1024 (`h = 9`); the two methods tie at `n = 1`. The evaluation includes a hybrid with cutoff 512 based on that threshold. It also times several hybrid cutoffs and includes the best candidate on the two largest measured power-of-two sizes. A tuned hybrid cutoff is distinct from the pure algorithms' running-time crossover. The summary reports an observed timing threshold only when the measured results support one; otherwise it says that no stable crossover was established.

The additions chart uses a symmetric-log y-axis to retain the zero count at `n = 1`. Other y-axes and all x-axes are logarithmic. Overlapping curves can occur when a hybrid uses the direct method throughout the tested range.

## Other commands

```bash
python3 run.py build
python3 run.py demo
python3 run.py --help
```

An optional CMake build is also available:

```bash
cmake -S . -B build-cmake -DCMAKE_BUILD_TYPE=Release
cmake --build build-cmake
ctest --test-dir build-cmake --output-on-failure
```

`src/matrix.hpp` contains the algorithms and trace recording. `src/main.cpp` handles input, output, timing, and native tests. `run.py` builds the program and creates the evaluation files. `web/animation.html` displays the recorded steps.
