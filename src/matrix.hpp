#pragma once

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

using Integer = std::int64_t;

struct Matrix {
    std::size_t n;
    std::vector<Integer> data;

    explicit Matrix(std::size_t size, Integer value = 0) : n(size) {
        if (n == 0 || n > std::numeric_limits<std::size_t>::max() / n ||
            n * n > data.max_size()) {
            throw std::runtime_error("Matrix size is too large.");
        }
        data.assign(n * n, value);
    }

    Integer& at(std::size_t row, std::size_t col) { return data[row * n + col]; }
    Integer at(std::size_t row, std::size_t col) const { return data[row * n + col]; }
    bool operator==(const Matrix& other) const { return n == other.n && data == other.data; }
};

struct Counts {
    std::uint64_t additions = 0;
    std::uint64_t multiplications = 0;
    std::uint64_t total() const { return additions + multiplications; }
};

inline std::size_t nextPowerOfTwo(std::size_t n) {
    std::size_t p = 1;
    while (p < n) {
        if (p > std::numeric_limits<std::size_t>::max() / 2)
            throw std::runtime_error("Matrix size is too large.");
        p *= 2;
    }
    return p;
}

inline Matrix block(const Matrix& a, std::size_t row, std::size_t col, std::size_t n) {
    Matrix b(n);
    for (std::size_t i = 0; i < n; ++i)
        std::copy_n(a.data.begin() + (row + i) * a.n + col, n, b.data.begin() + i * n);
    return b;
}

inline Matrix resizeMatrix(const Matrix& a, std::size_t n) {
    Matrix b(n);
    const auto overlap = std::min(a.n, n);
    for (std::size_t i = 0; i < overlap; ++i)
        std::copy_n(a.data.begin() + i * a.n, overlap, b.data.begin() + i * n);
    return b;
}

inline void writeString(std::ostream& out, const std::string& value) {
    out << '"';
    for (char c : value) {
        if (c == '"' || c == '\\') out << '\\';
        if (c == '\n') out << "\\n";
        else out << c;
    }
    out << '"';
}

inline void writeMatrixJson(std::ostream& out, const Matrix& a, bool strings = false) {
    out << '[';
    for (std::size_t i = 0; i < a.n; ++i) {
        if (i) out << ',';
        out << '[';
        for (std::size_t j = 0; j < a.n; ++j) {
            if (j) out << ',';
            if (strings) out << '"';
            out << a.at(i, j);
            if (strings) out << '"';
        }
        out << ']';
    }
    out << ']';
}

struct Trace {
    std::ostream& out;
    bool first = true;

    void event(const std::string& kind, const std::string& label, int depth,
               const Matrix& a, const Matrix& b, const Matrix& c,
               const Counts& counts, int row = -1, int col = -1, int k = -1,
               Integer left = 0, Integer right = 0, Integer value = 0) {
        if (!first) out << ',';
        first = false;
        out << "{\"kind\":";
        writeString(out, kind);
        out << ",\"label\":";
        writeString(out, label);
        out << ",\"depth\":" << depth << ",\"a\":";
        writeMatrixJson(out, a, true);
        out << ",\"b\":";
        writeMatrixJson(out, b, true);
        out << ",\"c\":";
        writeMatrixJson(out, c, true);
        out << ",\"row\":" << row << ",\"col\":" << col << ",\"k\":" << k
            << ",\"left\":\"" << left << "\",\"right\":\"" << right
            << "\",\"value\":\"" << value << "\",\"additions\":" << counts.additions
            << ",\"multiplications\":" << counts.multiplications << '}';
    }
};

template<bool CountOperations>
class Engine {
public:
    Counts counts;
    Trace* trace;

    explicit Engine(Trace* recorder = nullptr) : trace(recorder) {}

    Matrix multiply(const Matrix& a, const Matrix& b, const std::string& method,
                    std::size_t cutoff = 1) {
        if (a.n != b.n) throw std::runtime_error("Matrix sizes do not match.");
        if (method == "direct") return direct(a, b, "A x B", 0);
        if (method != "strassen" && method != "recursive" &&
            method != "hybrid" && method != "hybrid-recursive")
            throw std::runtime_error("Unknown algorithm: " + method);
        const bool hybrid = method == "hybrid" || method == "hybrid-recursive";
        const bool recursive = method == "recursive" || method == "hybrid-recursive";
        const std::size_t stop = hybrid ? cutoff : 1;
        if (stop == 0 || (stop & (stop - 1)) != 0)
            throw std::runtime_error("The hybrid cutoff must be a positive power of two.");
        if (recursive) return strassen(a, b, stop, "A x B", 0);
        const auto p = nextPowerOfTwo(a.n);
        if (p == a.n) return strassen(a, b, stop, "A x B", 0);
        Matrix ap = resizeMatrix(a, p), bp = resizeMatrix(b, p);
        if (trace) trace->event("pad", "Pad to the next power of two", 0,
                                ap, bp, Matrix(p), counts);
        Matrix c = resizeMatrix(strassen(ap, bp, stop, "A x B", 0), a.n);
        if (trace) trace->event("crop", "Keep the original rows and columns", 0,
                                a, b, c, counts);
        return c;
    }

private:
    Integer add(Integer a, Integer b) {
        Integer c;
        if (__builtin_add_overflow(a, b, &c)) throw std::overflow_error("Integer overflow; use smaller entries.");
        if constexpr (CountOperations) ++counts.additions;
        return c;
    }

    Integer subtract(Integer a, Integer b) {
        Integer c;
        if (__builtin_sub_overflow(a, b, &c)) throw std::overflow_error("Integer overflow; use smaller entries.");
        if constexpr (CountOperations) ++counts.additions;
        return c;
    }

    Integer product(Integer a, Integer b) {
        Integer c;
        if (__builtin_mul_overflow(a, b, &c)) throw std::overflow_error("Integer overflow; use smaller entries.");
        if constexpr (CountOperations) ++counts.multiplications;
        return c;
    }

    std::string label(const std::string& path, const char* operation) const {
        return trace ? path + " / " + operation : std::string();
    }

    Matrix combine(const Matrix& a, const Matrix& b, bool minus,
                   const std::string& name, int depth) {
        Matrix c(a.n);
        for (std::size_t i = 0; i < a.n; ++i) {
            for (std::size_t j = 0; j < a.n; ++j) {
                const auto x = a.at(i, j), y = b.at(i, j);
                c.at(i, j) = minus ? subtract(x, y) : add(x, y);
                if (trace) trace->event(minus ? "subtract" : "add", name, depth,
                    a, b, c, counts, static_cast<int>(i), static_cast<int>(j), -1,
                    x, y, c.at(i, j));
            }
        }
        return c;
    }

    Matrix direct(const Matrix& a, const Matrix& b, const std::string& name, int depth) {
        Matrix c(a.n);
        for (std::size_t i = 0; i < a.n; ++i) {
            for (std::size_t j = 0; j < a.n; ++j) {
                for (std::size_t k = 0; k < a.n; ++k) {
                    const auto term = product(a.at(i, k), b.at(k, j));
                    if (k == 0) c.at(i, j) = term;
                    if (trace) trace->event("multiply", name, depth, a, b, c, counts,
                        static_cast<int>(i), static_cast<int>(j), static_cast<int>(k),
                        a.at(i, k), b.at(k, j), term);
                    if (k > 0) {
                        const auto previous = c.at(i, j);
                        c.at(i, j) = add(previous, term);
                        if (trace) trace->event("accumulate", name, depth, a, b, c, counts,
                            static_cast<int>(i), static_cast<int>(j), static_cast<int>(k),
                            previous, term, c.at(i, j));
                    }
                }
            }
        }
        if (trace) trace->event("return", name, depth, a, b, c, counts);
        return c;
    }

    Matrix strassen(const Matrix& a, const Matrix& b, std::size_t cutoff,
                    const std::string& path, int depth) {
        if (a.n <= cutoff) return direct(a, b, path, depth);
        if (a.n % 2 != 0) {
            Matrix ap = resizeMatrix(a, a.n + 1), bp = resizeMatrix(b, b.n + 1);
            if (trace) trace->event("pad", label(path, "Add one zero row and column"),
                                    depth, ap, bp, Matrix(ap.n), counts);
            Matrix c = resizeMatrix(strassen(ap, bp, cutoff, path, depth), a.n);
            if (trace) trace->event("crop", label(path, "Discard padding"), depth, a, b, c, counts);
            return c;
        }
        const auto s = a.n / 2;
        Matrix a11 = block(a, 0, 0, s), a12 = block(a, 0, s, s);
        Matrix a21 = block(a, s, 0, s), a22 = block(a, s, s, s);
        Matrix b11 = block(b, 0, 0, s), b12 = block(b, 0, s, s);
        Matrix b21 = block(b, s, 0, s), b22 = block(b, s, s, s);
        if (trace) trace->event("split", label(path, "Split into four blocks"), depth, a, b, Matrix(a.n), counts);

        Matrix x = combine(a11, a22, false, label(path, "A11 + A22"), depth);
        Matrix y = combine(b11, b22, false, label(path, "B11 + B22"), depth);
        Matrix m1 = strassen(x, y, cutoff, label(path, "M1"), depth + 1);
        x = combine(a21, a22, false, label(path, "A21 + A22"), depth);
        Matrix m2 = strassen(x, b11, cutoff, label(path, "M2"), depth + 1);
        y = combine(b12, b22, true, label(path, "B12 - B22"), depth);
        Matrix m3 = strassen(a11, y, cutoff, label(path, "M3"), depth + 1);
        y = combine(b21, b11, true, label(path, "B21 - B11"), depth);
        Matrix m4 = strassen(a22, y, cutoff, label(path, "M4"), depth + 1);
        x = combine(a11, a12, false, label(path, "A11 + A12"), depth);
        Matrix m5 = strassen(x, b22, cutoff, label(path, "M5"), depth + 1);
        x = combine(a21, a11, true, label(path, "A21 - A11"), depth);
        y = combine(b11, b12, false, label(path, "B11 + B12"), depth);
        Matrix m6 = strassen(x, y, cutoff, label(path, "M6"), depth + 1);
        x = combine(a12, a22, true, label(path, "A12 - A22"), depth);
        y = combine(b21, b22, false, label(path, "B21 + B22"), depth);
        Matrix m7 = strassen(x, y, cutoff, label(path, "M7"), depth + 1);

        x = combine(m1, m4, false, label(path, "M1 + M4"), depth);
        y = combine(x, m5, true, label(path, "M1 + M4 - M5"), depth);
        Matrix c11 = combine(y, m7, false, label(path, "C11 = M1 + M4 - M5 + M7"), depth);
        Matrix c12 = combine(m3, m5, false, label(path, "C12 = M3 + M5"), depth);
        Matrix c21 = combine(m2, m4, false, label(path, "C21 = M2 + M4"), depth);
        x = combine(m1, m2, true, label(path, "M1 - M2"), depth);
        y = combine(x, m3, false, label(path, "M1 - M2 + M3"), depth);
        Matrix c22 = combine(y, m6, false, label(path, "C22 = M1 - M2 + M3 + M6"), depth);

        Matrix c(a.n);
        for (std::size_t i = 0; i < s; ++i) {
            for (std::size_t j = 0; j < s; ++j) {
                c.at(i, j) = c11.at(i, j);
                c.at(i, j + s) = c12.at(i, j);
                c.at(i + s, j) = c21.at(i, j);
                c.at(i + s, j + s) = c22.at(i, j);
            }
        }
        if (trace) trace->event("return", label(path, "Assemble C"), depth, a, b, c, counts);
        return c;
    }
};

inline Counts expectedCounts(std::size_t n, const std::string& method, std::size_t cutoff = 1) {
    if (method == "direct") return {n * n * (n - 1), n * n * n};
    if (method == "strassen" || method == "hybrid") n = nextPowerOfTwo(n);
    const auto stop = (method == "hybrid" || method == "hybrid-recursive") ? cutoff : 1;
    if (n <= stop) return expectedCounts(n, "direct");
    const auto s = (n + 1) / 2;
    Counts child = expectedCounts(s, "hybrid-recursive", stop);
    return {7 * child.additions + 18 * s * s, 7 * child.multiplications};
}
