import argparse
import csv
import html
import json
import os
from pathlib import Path
import platform
import random
import shlex
import shutil
import subprocess
import sys
import time
import webbrowser
from datetime import datetime, timezone


ROOT = Path(__file__).resolve().parent
BINARY = ROOT / "build" / "matrix"
METHODS = ("all", "direct", "strassen", "recursive", "hybrid", "hybrid-recursive")


def build(force=False):
    sources = list((ROOT / "src").glob("*"))
    if not force and BINARY.exists() and all(p.stat().st_mtime <= BINARY.stat().st_mtime for p in sources):
        return
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler or not shutil.which(compiler[0]):
        raise RuntimeError("A C++ compiler is needed. On macOS run: xcode-select --install")
    BINARY.parent.mkdir(exist_ok=True)
    subprocess.run(compiler + ["-std=c++17", "-O3", "-DNDEBUG", "-Wall", "-Wextra", "-Wpedantic",
                              str(ROOT / "src" / "main.cpp"), "-o", str(BINARY)], check=True)
    print("Build complete.", flush=True)


def call(arguments, capture=False):
    result = subprocess.run([str(BINARY)] + [str(x) for x in arguments], text=True,
                            capture_output=capture, check=False)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() if capture else "The program could not complete the command.")
    return result.stdout if capture else None


def counts(n, method, cutoff=1):
    if method == "direct":
        return n * n * (n - 1), n ** 3
    if method in ("strassen", "hybrid"):
        n = 1 << (n - 1).bit_length()
    stop = cutoff if method.startswith("hybrid") else 1
    if n <= stop:
        return counts(n, "direct")
    half = (n + 1) // 2
    a, m = counts(half, "hybrid-recursive", stop)
    return 7 * a + 18 * half * half, 7 * m


def operation_crossover():
    for k in range(1, 64):
        n = 1 << k
        if sum(counts(n, "strassen")) < sum(counts(n, "direct")):
            return k - 1, n // 2, n
    raise RuntimeError("No theoretical operation crossover found.")


def sample(n):
    generator = random.Random(2026 + n)
    a = [[generator.randint(1, 9) for _ in range(n)] for _ in range(n)]
    b = [[generator.randint(1, 9) for _ in range(n)] for _ in range(n)]
    return a, b


def write_input(path, a, b):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(len(a)) + "\n" + "\n".join(" ".join(map(str, row)) for row in a + b) + "\n")


def demonstrate(output):
    directory = output / "correctness"
    directory.mkdir(parents=True, exist_ok=True)
    for n in (3, 5, 7, 9):
        a, b = sample(n)
        path = directory / f"input_{n}.txt"
        write_input(path, a, b)
        answer = json.loads(call(["file", "--input", path, "--method", "all", "--cutoff", 2,
                                  "--display-limit", 9, "--json"], capture=True))
        expected = [[sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
        sections = [f"n = {n}", "A", *[" ".join(map(str, r)) for r in a], "B",
                    *[" ".join(map(str, r)) for r in b]]
        for result in answer["results"]:
            if result["matrix"] != expected:
                raise RuntimeError(f"Correctness demonstration failed at n={n}.")
            product_path = directory / f"n{n}_{result['method']}.txt"
            product_path.write_text("\n".join(" ".join(map(str, r)) for r in result["matrix"]) + "\n")
            sections += [f"C ({result['method']})", *[" ".join(map(str, r)) for r in result["matrix"]]]
        sections.append("All five results agree with an independent integer calculation.")
        (directory / f"comparison_{n}.txt").write_text("\n".join(sections) + "\n")
    print("Correctness examples saved for n = 3, 5, 7, 9.", flush=True)


def csv_file(path, header, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def plot_results(output, groups, datasets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 120, "savefig.dpi": 180})
    colors = ("#2454bd", "#d25135", "#008b7c", "#9255bd", "#b47b13")
    styles = ("-", "--", "-.", ":", (0, (5, 1, 1, 1)))
    pages = []
    for folder, title, variants, sizes in groups:
        directory = output / folder
        directory.mkdir(parents=True, exist_ok=True)
        tables = []
        for key, label, method, cutoff in variants:
            data = [datasets[(n, method, cutoff)] for n in sizes]
            csv_file(directory / f"{key}_counts.csv",
                     ("n", "additions_subtractions", "multiplications", "total_operations"),
                     [(d["n"], d["additions"], d["multiplications"], d["total"]) for d in data])
            csv_file(directory / f"{key}_times.csv", ("n", "seconds"),
                     [(d["n"], f"{d['seconds']:.12g}") for d in data])
            table = "<tr><th>n</th><th>Add/sub</th><th>Multiply</th><th>Total</th><th>Seconds</th></tr>"
            for d in data:
                table += (f"<tr><td>{d['n']}</td><td>{d['additions']:,}</td><td>{d['multiplications']:,}</td>"
                          f"<td>{d['total']:,}</td><td>{d['seconds']:.6g}</td></tr>")
            tables.append(f"<h3>{html.escape(label)}</h3><div class='table'><table>{table}</table></div>"
                          f"<p><a href='{folder}/{key}_counts.csv'>Counts CSV</a> · "
                          f"<a href='{folder}/{key}_times.csv'>Times CSV</a></p>")
        images = []
        for field, ylabel, name in (("additions", "Additions and subtractions", "additions"),
                                    ("multiplications", "Multiplications", "multiplications"),
                                    ("total", "Total arithmetic operations", "total_operations"),
                                    ("seconds", "Seconds per multiplication", "running_time")):
            fig, ax = plt.subplots(figsize=(9, 5.9))
            for index, (key, label, method, cutoff) in enumerate(variants):
                data = [datasets[(n, method, cutoff)] for n in sizes]
                ax.plot(sizes, [d[field] for d in data], label=label, color=colors[index],
                        linestyle=styles[index], marker=("o", "s", "^", "D", "v")[index],
                        markersize=4, markerfacecolor="none", linewidth=1.7)
            ax.set_xscale("log", base=2)
            if field == "additions":
                ax.set_yscale("symlog", linthresh=1)
                ax.set_ylim(bottom=0)
            else:
                ax.set_yscale("log")
            ax.set_xticks(sizes, [str(n) for n in sizes], rotation=35 if len(sizes) > 9 else 0)
            ax.set_xlabel("Matrix size n")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(True, which="major", alpha=0.22)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, ncol=2)
            if field == "additions" and 1 in sizes:
                fig.text(0.02, 0.012, "Zero at n = 1 is retained using a symmetric-log y axis.", fontsize=8)
            fig.tight_layout(rect=(0, 0.03, 1, 1))
            fig.savefig(directory / f"{name}.png", bbox_inches="tight")
            fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
            plt.close(fig)
            images.append(f"<a href='{folder}/{name}.pdf'><img src='{folder}/{name}.png' alt='{html.escape(ylabel)}'></a>")
        pages.append(f"<section id='{folder}'><h2>{html.escape(title)}</h2><div class='charts'>"
                     + "".join(images) + "</div>" + "".join(tables) + "</section>")
    return pages


def timing_crossover(sizes, datasets):
    wins = [datasets[(n, "strassen", 1)]["seconds"] < datasets[(n, "direct", 1)]["seconds"] for n in sizes]
    for index in range(2, len(sizes) - 1):
        if all(not x for x in wins[1:index]) and all(wins[index:]):
            return (f"Observed timing crossover: h = {sizes[index - 1].bit_length() - 1}, "
                    f"with Strassen faster from n = {sizes[index]} through n = {sizes[-1]}. "
                    "This is an estimate over the tested sizes, not a guarantee for larger sizes.")
    if not any(wins[1:]):
        return (f"No running-time crossover was observed for n = 2 through n = {sizes[-1]}. "
                "A larger timing threshold cannot be inferred from these measurements.")
    return ("No stable running-time threshold was established. The timing curves cross or the "
            "Strassen advantage has fewer than two measured sizes. Small timings are sensitive to noise.")


def evaluate(args):
    cache = ROOT / "build" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))
    try:
        import matplotlib
    except ImportError:
        raise RuntimeError("Install the plotting dependency: python3 -m pip install -r requirements.txt")
    if args.trials < 1 or args.min_ms < 1 or args.limit_seconds <= 0 or args.memory_mb < 1:
        raise RuntimeError("Benchmark limits, repetitions, and trial counts must be positive.")
    automatic = args.max_power == "auto"
    maximum = 16 if automatic else int(args.max_power)
    if maximum < 2 or maximum > 16:
        raise RuntimeError("Use --max-power auto or an exponent from 2 through 16.")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    datasets = {}
    started = time.monotonic()

    def bench(n, method, cutoff=1):
        key = n, method, cutoff
        if key not in datasets:
            record = json.loads(call(["bench", "--n", n, "--method", method, "--cutoff", cutoff,
                                      "--min-ms", args.min_ms, "--trials", args.trials], capture=True))
            a, m = counts(n, method, cutoff)
            if (record["additions"], record["multiplications"], record["total"]) != (a, m, a + m):
                raise RuntimeError(f"Formula check failed for {method}, n={n}.")
            datasets[key] = record
            (output / "measurements.json").write_text(json.dumps(list(datasets.values()), indent=2) + "\n")
            print(f"n={n:<5} {method:<17} cutoff={cutoff:<4} {record['seconds']:.6g} s", flush=True)
        return datasets[key]

    sizes = []
    reason = "Reached the requested maximum exponent."
    for k in range(maximum + 1):
        n = 1 << k
        estimated_memory = 64 * n * n * 8
        if estimated_memory > args.memory_mb * 1024 ** 2:
            reason = f"Stopped before n={n}: conservative working-memory estimate exceeds {args.memory_mb} MiB."
            break
        if automatic and sizes and n >= 8:
            previous = max(datasets[(sizes[-1], method, 1)][field]
                           for method in ("direct", "strassen") for field in ("seconds", "counted_seconds"))
            if previous * 8 > args.limit_seconds:
                reason = (f"Stopped before n={n}: projected next multiplication exceeds the "
                          f"{args.limit_seconds:g}-second per-run budget (previous maximum × 8).")
                break
        bench(n, "direct")
        bench(n, "strassen")
        sizes.append(n)
    if len(sizes) < 3:
        raise RuntimeError("The resource budget is too small; increase --memory-mb or --limit-seconds.")
    h, count_cutoff, first_win = operation_crossover()
    tuning_sizes = sizes[-2:]
    candidates = [1 << k for k in range(sizes[-1].bit_length())]
    scores = []
    for cutoff in candidates:
        ratios = [bench(n, "hybrid", cutoff)["seconds"] / datasets[(n, "direct", 1)]["seconds"]
                  for n in tuning_sizes]
        score = (ratios[0] * ratios[1]) ** 0.5
        scores.append((score, cutoff))
    tuned_cutoff = min(scores)[1]
    csv_file(output / "cutoff_tuning.csv", ("cutoff", "geometric_mean_time_ratio_to_direct"),
             [(cutoff, score) for score, cutoff in scores])
    main_variants = [
        ("direct", "Direct", "direct", 1),
        ("strassen", "Strassen", "strassen", 1),
        ("hybrid_count", f"Hybrid (count threshold, b={count_cutoff})", "hybrid", count_cutoff),
        ("hybrid_time", f"Hybrid (timed tuning, b={tuned_cutoff})", "hybrid", tuned_cutoff),
    ]
    groups = [("powers_of_two", "Powers of two", main_variants, sizes)]
    arbitrary_variants = [
        ("direct", "Direct", "direct", 1),
        ("strassen", "Strassen: pad to power of two", "strassen", 1),
        ("recursive", "Strassen: pad odd levels", "recursive", 1),
        ("hybrid", f"Hybrid: power-of-two padding, b={tuned_cutoff}", "hybrid", tuned_cutoff),
        ("hybrid_recursive", f"Hybrid: pad odd levels, b={tuned_cutoff}", "hybrid-recursive", tuned_cutoff),
    ]
    for folder, title, formula in (
        ("power_plus_one", "Family: n = 2^k + 1", lambda k: (1 << k) + 1),
        ("power_minus_one", "Family: n = 2^(k+1) - 1", lambda k: (1 << (k + 1)) - 1),
        ("three_times_power", "Family: n = 3 × 2^(k-1)", lambda k: 3 * (1 << (k - 1))),
    ):
        family = [formula(k) for k in range(1, sizes[-1].bit_length()) if formula(k) <= sizes[-1]]
        groups.append((folder, title, arbitrary_variants, family))
    for folder, title, variants, family in groups:
        for n in family:
            for key, label, method, cutoff in variants:
                bench(n, method, cutoff)
    demonstrate(output)
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    compiler_version = subprocess.run(compiler + ["--version"], capture_output=True, text=True, check=True).stdout.splitlines()[0]
    timing_statement = timing_crossover(sizes, datasets)
    summary = [
        "Matrix multiplication evaluation", "",
        f"Largest measured power of two: n={sizes[-1]} (k={sizes[-1].bit_length() - 1}).", reason,
        "This is the largest tested size within the selected budget, not an absolute hardware limit.",
        "All benchmark inputs contain only ones. Every output entry was checked against n.",
        "Every displayed count was collected during execution and checked against a separate recurrence.", "",
        f"Operation-count crossover: h={h}, direct wins through n={count_cutoff}; Strassen wins from n={first_win}.",
        "This crossover follows the formulas; values beyond the measured range were not benchmarked.",
        "The n=1 operation counts tie. Beyond the crossover, the ratio keeps decreasing for powers of two.",
        timing_statement,
        f"Count-threshold hybrid: b={count_cutoff}. Timed hybrid: b={tuned_cutoff}.",
        f"Timed cutoff selected from {candidates} at sizes {tuning_sizes} using the geometric mean of time ratios.",
        "Cutoff tuning is separate from the pure direct/Strassen crossover; it is sensitive to this machine and workload.", "",
        f"Timing: median of {args.trials} trial averages, each targeting at least {args.min_ms} ms.",
        "Each average is total wall-clock time divided by the actual repetition count.",
        "A steady clock is used. Counts, validation, input generation, file I/O, and plotting are outside timing.",
        "Kernel timing includes allocation, splitting, padding, recombination, overflow checks, and result destruction.",
        "Raw trial averages and repetition counts are in measurements.json. Inputs are reused between repetitions.",
        "All methods run serially. Re-run locally for the measurements used in the final report.", "",
        "Direct counts: M(n)=n^3; A(n)=n^2(n-1); T(n)=2n^3-n^2.",
        "Strassen for n=2^k: M(n)=7^k; A(n)=6(7^k-4^k); T(n)=7^(k+1)-6*4^k.",
        "Hybrid for n=b*2^L: M(n)=7^L*b^3; A(n)=7^L*b^2*(b-1)+6*b^2*(7^L-4^L).",
        "If n<=b, the hybrid uses the direct counts. Full padding uses p=2^ceil(log2(n)).",
        "Odd-level padding uses s=ceil(n/2): M(n)=7*M(s), A(n)=7*A(s)+18*s^2, with a direct base case.",
        "Only scalar additions, subtractions, and multiplications are counted. Copies and indexing are excluded.",
        "No multiplication by zero is skipped. A first product is assigned without adding it to zero.", "",
        f"System: {platform.platform()}", f"Architecture: {platform.machine()}",
        f"Compiler: {compiler_version}", "Build flags: -std=c++17 -O3 -DNDEBUG",
        f"Run time: {datetime.now(timezone.utc).isoformat()}",
    ]
    (output / "summary.txt").write_text("\n".join(summary) + "\n")
    metadata = {"max_n": sizes[-1], "max_power": sizes[-1].bit_length() - 1,
                "count_h": h, "count_cutoff": count_cutoff, "timed_cutoff": tuned_cutoff,
                "min_ms": args.min_ms, "trials": args.trials, "stop_reason": reason,
                "timing_crossover": timing_statement, "compiler": compiler_version,
                "platform": platform.platform(), "architecture": platform.machine(),
                "elapsed_seconds": time.monotonic() - started}
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print("Generating tables and charts...", flush=True)
    pages = plot_results(output, groups, datasets)
    navigation = " · ".join(f"<a href='#{folder}'>{html.escape(title)}</a>" for folder, title, _, _ in groups)
    page = ("<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>"
            "<title>Matrix multiplication results</title><style>body{max-width:1180px;margin:40px auto;padding:0 22px;"
            "font:16px/1.6 system-ui;color:#1d2939;background:#f9fafb}a{color:#2454bd}h1{line-height:1.2}"
            "section{margin-top:64px}pre{white-space:pre-wrap;font:14px/1.6 system-ui;background:white;padding:24px;border:1px solid #ddd}"
            ".charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px}img{width:100%;background:white}"
            "table{border-collapse:collapse;width:100%;background:white}td,th{text-align:right;padding:8px 14px;border-bottom:1px solid #ddd}"
            "th:first-child,td:first-child{text-align:left}.table{overflow-x:auto}</style><h1>Matrix multiplication results</h1>"
            f"<nav>{navigation}</nav><p><a href='summary.txt'>Evaluation notes</a> · <a href='measurements.json'>Raw measurements</a> · "
            "<a href='cutoff_tuning.csv'>Cutoff tuning</a></p>"
            f"<pre>{html.escape(chr(10).join(summary))}</pre>" + "".join(pages) + "</html>")
    (output / "index.html").write_text(page)
    print(f"\nFinished. Open {output / 'index.html'}\n{timing_statement}\nHybrid cutoff: {tuned_cutoff}", flush=True)
    if args.open:
        webbrowser.open((output / "index.html").as_uri())


def animate(args):
    if args.size < 1 or args.size > 8:
        raise RuntimeError("Choose an animation size from 1 through 8.")
    directory = ROOT / "results" / "animation"
    directory.mkdir(parents=True, exist_ok=True)
    if args.input:
        source = Path(args.input).resolve()
    else:
        source = directory / "input.txt"
        a, b = sample(args.size)
        write_input(source, a, b)
    traces = {}
    for method in METHODS[1:]:
        path = directory / f"{method}.json"
        call(["trace", "--input", source, "--output", path, "--method", method, "--cutoff", args.cutoff])
        traces[method] = json.loads(path.read_text())
    page = (ROOT / "web" / "animation.html").read_text()
    page = page.replace("__TRACE_DATA__", json.dumps(traces, separators=(",", ":")))
    destination = directory / "index.html"
    destination.write_text(page)
    print(f"Animation: {destination}")
    if not args.no_open:
        webbrowser.open(destination.as_uri())


def parser():
    result = argparse.ArgumentParser(description="Matrix multiplication project")
    commands = result.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="Compile the C++ program")
    commands.add_parser("test", help="Run correctness and input/output tests")
    for name in ("interactive", "file"):
        command = commands.add_parser(name)
        if name == "file":
            command.add_argument("input", nargs="?", default=str(ROOT / "samples" / "input4.txt"))
        command.add_argument("--method", choices=METHODS, default="all")
        command.add_argument("--cutoff", type=int, default=64)
        command.add_argument("--output")
        command.add_argument("--display-limit", type=int, default=8)
    command = commands.add_parser("evaluate", help="Generate all tables, charts, and correctness examples")
    command.add_argument("--max-power", default="auto", help="Largest k for n=2^k, or auto (default)")
    command.add_argument("--limit-seconds", type=float, default=3.0, help="Automatic per-run projection budget")
    command.add_argument("--memory-mb", type=int, default=512, help="Conservative working-memory budget")
    command.add_argument("--min-ms", type=int, default=40)
    command.add_argument("--trials", type=int, default=3)
    command.add_argument("--output", default=str(ROOT / "results"))
    command.add_argument("--open", action="store_true")
    command = commands.add_parser("demo", help="Save correctness examples for n=3,5,7,9")
    command.add_argument("--output", default=str(ROOT / "results"))
    command = commands.add_parser("animate", help="Open the separate step-by-step animation")
    command.add_argument("--size", type=int, default=2)
    command.add_argument("--input")
    command.add_argument("--cutoff", type=int, default=2)
    command.add_argument("--no-open", action="store_true")
    return result


def main():
    args = parser().parse_args()
    try:
        build(force=args.command == "build")
        if args.command == "test":
            call(["test"])
            subprocess.run([sys.executable, str(ROOT / "tests" / "test_project.py"), str(BINARY)], check=True)
        elif args.command in ("file", "interactive"):
            arguments = [args.command, "--method", args.method, "--cutoff", args.cutoff,
                         "--display-limit", args.display_limit]
            if args.command == "file":
                arguments += ["--input", args.input]
            if args.output:
                arguments += ["--output", args.output]
            call(arguments)
        elif args.command == "evaluate":
            evaluate(args)
        elif args.command == "demo":
            demonstrate(Path(args.output).resolve())
        elif args.command == "animate":
            animate(args)
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped. Completed benchmark measurements remain in measurements.json.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
