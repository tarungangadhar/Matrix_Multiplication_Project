#include "matrix.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>

using Clock = std::chrono::steady_clock;
using Options = std::map<std::string, std::string>;
volatile Integer resultSink = 0;

Options parseOptions(int argc, char** argv) {
    Options options;
    const std::vector<std::string> valued = {
        "input", "output", "method", "cutoff", "n", "min-ms", "trials", "display-limit"
    };
    for (int i = 2; i < argc; ++i) {
        std::string key = argv[i];
        if (key == "--json") { options["json"] = "true"; continue; }
        if (key.rfind("--", 0) != 0) throw std::runtime_error("Expected an option, got: " + key);
        key = key.substr(2);
        if (std::find(valued.begin(), valued.end(), key) == valued.end())
            throw std::runtime_error("Unknown option: --" + key);
        if (++i == argc) throw std::runtime_error("Missing value for --" + key);
        options[key] = argv[i];
    }
    return options;
}

std::string option(const Options& o, const std::string& key, const std::string& fallback) {
    const auto it = o.find(key);
    return it == o.end() ? fallback : it->second;
}

std::size_t positiveNumber(const std::string& text) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Expected a positive integer: " + text);
    std::size_t used = 0;
    const auto n = std::stoull(text, &used);
    if (used != text.size() || n == 0 || n > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("Expected a positive integer: " + text);
    return static_cast<std::size_t>(n);
}

std::pair<Matrix, Matrix> readInput(std::istream& in) {
    std::string line, extra;
    if (!std::getline(in, line)) throw std::runtime_error("Missing matrix size.");
    std::istringstream first(line);
    std::string size;
    if (!(first >> size) || (first >> extra)) throw std::runtime_error("The first line must contain only n.");
    const auto n = positiveNumber(size);
    Matrix a(n), b(n);
    for (int which = 0; which < 2; ++which) {
        Matrix& matrix = which == 0 ? a : b;
        for (std::size_t i = 0; i < n; ++i) {
            if (!std::getline(in, line)) throw std::runtime_error("Not enough matrix rows.");
            std::istringstream row(line);
            for (std::size_t j = 0; j < n; ++j) {
                if (!(row >> matrix.at(i, j)) || matrix.at(i, j) <= 0)
                    throw std::runtime_error("Each row must contain n positive 64-bit integers.");
            }
            if (row >> extra) throw std::runtime_error("Too many entries in a row.");
        }
    }
    if (in >> extra) throw std::runtime_error("Unexpected data after matrix B.");
    return {std::move(a), std::move(b)};
}

std::pair<Matrix, Matrix> inputFile(const std::string& path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("Cannot open input file: " + path);
    return readInput(file);
}

std::ofstream outputFile(const std::string& path) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    std::ofstream file(path);
    if (!file) throw std::runtime_error("Cannot write output file: " + path);
    file << std::setprecision(17);
    return file;
}

void printMatrix(std::ostream& out, const Matrix& a) {
    for (std::size_t i = 0; i < a.n; ++i) {
        for (std::size_t j = 0; j < a.n; ++j) {
            if (j) out << ' ';
            out << a.at(i, j);
        }
        out << '\n';
    }
}

void printEquation(const Matrix& a, const Matrix& b, const Matrix& c) {
    std::size_t width = 1;
    for (const Matrix* matrix : {&a, &b, &c})
        for (auto value : matrix->data) width = std::max(width, std::to_string(value).size());
    std::cout << "C = A x B\n";
    for (std::size_t i = 0; i < a.n; ++i) {
        for (const Matrix* matrix : {&c, &a, &b}) {
            std::cout << "[ ";
            for (std::size_t j = 0; j < a.n; ++j)
                std::cout << std::setw(static_cast<int>(width)) << matrix->at(i, j) << ' ';
            std::cout << ']';
            if (matrix == &c) std::cout << (i == a.n / 2 ? " = " : "   ");
            if (matrix == &a) std::cout << (i == a.n / 2 ? " x " : "   ");
        }
        std::cout << '\n';
    }
}

std::vector<std::string> methods(const Options& o) {
    const auto method = option(o, "method", "all");
    if (method == "all") return {"direct", "strassen", "recursive", "hybrid", "hybrid-recursive"};
    return {method};
}

void solve(const Matrix& a, const Matrix& b, const Options& o) {
    const auto cutoff = positiveNumber(option(o, "cutoff", "64"));
    const auto limit = positiveNumber(option(o, "display-limit", "8"));
    const bool json = o.count("json") != 0;
    Matrix reference(a.n);
    bool first = true;
    if (json) std::cout << "{\"n\":" << a.n << ",\"results\":[";
    for (const auto& method : methods(o)) {
        Engine<true> engine;
        const auto start = Clock::now();
        Matrix c = engine.multiply(a, b, method, cutoff);
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        if (!first && !(c == reference)) throw std::runtime_error("The algorithms produced different results.");
        const auto expected = expectedCounts(a.n, method, cutoff);
        if (engine.counts.additions != expected.additions || engine.counts.multiplications != expected.multiplications)
            throw std::runtime_error("Operation-count verification failed.");
        if (json) {
            if (!first) std::cout << ',';
            std::cout << "{\"method\":";
            writeString(std::cout, method);
            std::cout << ",\"matrix\":";
            writeMatrixJson(std::cout, c);
            std::cout << ",\"additions\":" << engine.counts.additions
                      << ",\"multiplications\":" << engine.counts.multiplications
                      << ",\"total\":" << engine.counts.total()
                      << ",\"counted_seconds\":" << seconds << '}';
        } else {
            if (first && a.n <= limit) printEquation(a, b, c);
            std::cout << method;
            if (method.rfind("hybrid", 0) == 0) std::cout << " (cutoff " << cutoff << ')';
            std::cout << ": additions/subtractions=" << engine.counts.additions
                      << ", multiplications=" << engine.counts.multiplications
                      << ", total=" << engine.counts.total() << '\n';
        }
        if (first) reference = std::move(c);
        first = false;
    }
    if (json) std::cout << "]}\n";
    if (a.n > limit || o.count("output")) {
        const auto path = option(o, "output", "results/product.txt");
        auto file = outputFile(path);
        printMatrix(file, reference);
        if (!json) std::cout << "Product saved to " << path << '\n';
    }
    if (!json) {
        if (methods(o).size() > 1) std::cout << "Results agree; operation counts match the formulas.\n";
        else std::cout << "Operation counts match the formulas.\n";
    }
}

struct Timing {
    double median;
    std::vector<double> seconds;
    std::vector<std::size_t> repetitions;
};

Timing measure(const Matrix& a, const Matrix& b, const std::string& method,
               std::size_t cutoff, double minimumSeconds, std::size_t trials) {
    Engine<false> warm;
    const auto warmStart = Clock::now();
    Matrix initial = warm.multiply(a, b, method, cutoff);
    resultSink = initial.data[0];
    const double pilot = std::chrono::duration<double>(Clock::now() - warmStart).count();
    std::size_t repeats = static_cast<std::size_t>(std::min(1000000.0,
        std::max(1.0, minimumSeconds / std::max(pilot, 1e-9))));
    Timing timing{};
    for (std::size_t trial = 0; trial < trials; ++trial) {
        for (;;) {
            const auto start = Clock::now();
            for (std::size_t r = 0; r < repeats; ++r) {
                Engine<false> engine;
                Matrix c = engine.multiply(a, b, method, cutoff);
                resultSink = c.data[0];
            }
            const double elapsed = std::chrono::duration<double>(Clock::now() - start).count();
            if (elapsed >= minimumSeconds || repeats >= 10000000) {
                timing.seconds.push_back(elapsed / static_cast<double>(repeats));
                timing.repetitions.push_back(repeats);
                break;
            }
            repeats = std::min<std::size_t>(10000000, repeats * 2);
        }
    }
    auto sorted = timing.seconds;
    std::sort(sorted.begin(), sorted.end());
    timing.median = sorted[sorted.size() / 2];
    if (sorted.size() % 2 == 0) timing.median = (sorted[sorted.size() / 2 - 1] + timing.median) / 2;
    return timing;
}

void benchmark(const Options& o) {
    const auto n = positiveNumber(option(o, "n", "1"));
    const auto method = option(o, "method", "direct");
    const auto cutoff = positiveNumber(option(o, "cutoff", "64"));
    const auto milliseconds = positiveNumber(option(o, "min-ms", "40"));
    const auto trials = positiveNumber(option(o, "trials", "3"));
    Matrix a(n, 1), b(n, 1);
    Engine<true> counter;
    const auto start = Clock::now();
    Matrix c = counter.multiply(a, b, method, cutoff);
    const double countedSeconds = std::chrono::duration<double>(Clock::now() - start).count();
    for (auto value : c.data)
        if (value != static_cast<Integer>(n)) throw std::runtime_error("Benchmark correctness check failed.");
    const auto expected = expectedCounts(n, method, cutoff);
    if (counter.counts.additions != expected.additions || counter.counts.multiplications != expected.multiplications)
        throw std::runtime_error("Benchmark operation-count check failed.");
    const auto timing = measure(a, b, method, cutoff, milliseconds / 1000.0, trials);
    std::cout << "{\"n\":" << n << ",\"method\":";
    writeString(std::cout, method);
    std::cout << ",\"cutoff\":" << cutoff << ",\"additions\":" << counter.counts.additions
              << ",\"multiplications\":" << counter.counts.multiplications
              << ",\"total\":" << counter.counts.total()
              << ",\"counted_seconds\":" << countedSeconds << ",\"seconds\":" << timing.median
              << ",\"trial_seconds\":[";
    for (std::size_t i = 0; i < timing.seconds.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << timing.seconds[i];
    }
    std::cout << "],\"repetitions\":[";
    for (std::size_t i = 0; i < timing.repetitions.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << timing.repetitions[i];
    }
    std::cout << "]}\n";
}

void trace(const Options& o) {
    auto [a, b] = inputFile(option(o, "input", "samples/input4.txt"));
    if (a.n > 8) throw std::runtime_error("Animation accepts sizes 1 through 8.");
    const auto method = option(o, "method", "strassen");
    const auto cutoff = positiveNumber(option(o, "cutoff", "2"));
    const auto path = option(o, "output", "results/trace.json");
    const auto timing = measure(a, b, method, cutoff, 0.02, 3);
    auto out = outputFile(path);
    out << "{\"method\":";
    writeString(out, method);
    out << ",\"cutoff\":" << cutoff << ",\"n\":" << a.n
        << ",\"kernel_seconds\":" << timing.median << ",\"a\":";
    writeMatrixJson(out, a, true);
    out << ",\"b\":";
    writeMatrixJson(out, b, true);
    out << ",\"events\":[";
    Trace recorder{out};
    Engine<true> engine(&recorder);
    Matrix c = engine.multiply(a, b, method, cutoff);
    recorder.event("done", "C = A x B", 0, a, b, c, engine.counts);
    out << "],\"result\":";
    writeMatrixJson(out, c, true);
    out << ",\"additions\":" << engine.counts.additions
        << ",\"multiplications\":" << engine.counts.multiplications << "}\n";
    std::cout << "Animation data saved to " << path << '\n';
}

void selfTest() {
    std::mt19937 generator(2026);
    std::size_t checks = 0;
    for (std::size_t n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33}) {
        Matrix a(n), b(n);
        for (auto& value : a.data) value = 1 + generator() % 9;
        for (auto& value : b.data) value = 1 + generator() % 9;
        Matrix reference(n);
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                for (std::size_t k = 0; k < n; ++k)
                    reference.at(i, j) += a.at(i, k) * b.at(k, j);
        for (const std::string method : {"direct", "strassen", "recursive", "hybrid", "hybrid-recursive"}) {
            for (std::size_t cutoff : {1, 2, 8, 64}) {
                Engine<true> counted;
                Engine<false> uncounted;
                const auto c = counted.multiply(a, b, method, cutoff);
                if (!(c == reference) || !(uncounted.multiply(a, b, method, cutoff) == reference))
                    throw std::runtime_error("Correctness test failed at n=" + std::to_string(n));
                const auto expected = expectedCounts(n, method, cutoff);
                if (counted.counts.additions != expected.additions || counted.counts.multiplications != expected.multiplications)
                    throw std::runtime_error("Count test failed at n=" + std::to_string(n));
                ++checks;
            }
        }
    }
    Matrix large(1, std::numeric_limits<Integer>::max()), two(1, 2);
    bool caught = false;
    try { Engine<false>().multiply(large, two, "direct"); }
    catch (const std::overflow_error&) { caught = true; }
    if (!caught) throw std::runtime_error("Overflow test failed.");
    std::cout << "Passed " << checks << " algorithm/count checks and the overflow check.\n";
}

int main(int argc, char** argv) {
    try {
        std::cout << std::setprecision(17);
        const std::string command = argc > 1 ? argv[1] : "interactive";
        const auto o = parseOptions(argc, argv);
        if (command == "interactive") {
            std::cout << "Matrix multiplication\nAlgorithms: direct, Strassen, recursive padding, and hybrids.\n";
            for (;;) {
                std::cout << "\nEnter n, or q to quit: " << std::flush;
                std::string line;
                if (!std::getline(std::cin, line) || line == "q" || line == "Q") break;
                try {
                    const auto n = positiveNumber(line);
                    std::string input = line + "\n";
                    for (int which = 0; which < 2; ++which) {
                        std::cout << "Enter " << (which == 0 ? "A" : "B") << " (" << n
                                  << " rows, " << n << " positive integers per row):\n";
                        for (std::size_t i = 0; i < n; ++i) {
                            std::cout << "Row " << i + 1 << ": " << std::flush;
                            if (!std::getline(std::cin, line)) return 0;
                            input += line + "\n";
                        }
                    }
                    std::istringstream stream(input);
                    auto [a, b] = readInput(stream);
                    solve(a, b, o);
                } catch (const std::exception& error) {
                    std::cout << "Error: " << error.what() << " Please enter a new input.\n";
                }
            }
        } else if (command == "file") {
            auto [a, b] = inputFile(option(o, "input", "samples/input4.txt"));
            solve(a, b, o);
        } else if (command == "bench") benchmark(o);
        else if (command == "trace") trace(o);
        else if (command == "test") selfTest();
        else throw std::runtime_error("Commands: interactive, file, bench, trace, test.");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
