import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest


BINARY = Path(sys.argv.pop(1)).resolve()


def encode(a, b):
    return str(len(a)) + "\n" + "\n".join(" ".join(map(str, row)) for row in a + b) + "\n"


def reference(a, b):
    n = len(a)
    return [[sum(a[i][k] * b[k][j] for k in range(n)) for j in range(n)] for i in range(n)]


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def run_program(self, *args, input=None):
        return subprocess.run([str(BINARY), *map(str, args)], input=input, text=True,
                              capture_output=True, cwd=self.directory)

    def input_file(self, a, b):
        path = self.directory / "input.txt"
        path.write_text(encode(a, b))
        return path

    def test_assignment_example(self):
        a = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 1, 2, 3], [4, 5, 6, 7]]
        b = [[11, 12, 13, 14], [15, 16, 17, 18], [19, 11, 12, 13], [14, 15, 16, 17]]
        run = self.run_program("file", "--input", self.input_file(a, b), "--json")
        self.assertEqual(run.returncode, 0, run.stderr)
        expected = [[154, 137, 147, 157], [390, 353, 379, 405], [194, 191, 206, 221], [331, 299, 321, 343]]
        for result in json.loads(run.stdout)["results"]:
            self.assertEqual(result["matrix"], expected)

    def test_random_positive_inputs(self):
        generator = random.Random(70010)
        for n in (1, 2, 3, 5, 7, 9, 10, 17):
            a = [[generator.randint(1, 100) for _ in range(n)] for _ in range(n)]
            b = [[generator.randint(1, 100) for _ in range(n)] for _ in range(n)]
            run = self.run_program("file", "--input", self.input_file(a, b), "--json", "--cutoff", 2,
                                   "--display-limit", 32)
            self.assertEqual(run.returncode, 0, run.stderr)
            for result in json.loads(run.stdout)["results"]:
                self.assertEqual(result["matrix"], reference(a, b), (n, result["method"]))

    def test_known_operation_counts(self):
        for n, additions, multiplications in ((1, 0, 1), (2, 18, 7), (4, 198, 49), (8, 1674, 343)):
            a = [[1] * n for _ in range(n)]
            run = self.run_program("file", "--input", self.input_file(a, a), "--method", "strassen", "--json")
            result = json.loads(run.stdout)["results"][0]
            self.assertEqual((result["additions"], result["multiplications"]), (additions, multiplications))

    def test_padding_counts_are_different(self):
        a = [[1] * 9 for _ in range(9)]
        run = self.run_program("file", "--input", self.input_file(a, a), "--json", "--display-limit", 9)
        data = {d["method"]: d for d in json.loads(run.stdout)["results"]}
        self.assertLess(data["recursive"]["additions"], data["strassen"]["additions"])
        self.assertEqual(data["recursive"]["matrix"], [[9] * 9 for _ in range(9)])

    def test_large_output_has_only_matrix_rows(self):
        a = [[1] * 9 for _ in range(9)]
        destination = self.directory / "nested" / "product.txt"
        run = self.run_program("file", "--input", self.input_file(a, a), "--output", destination)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(destination.read_text().splitlines(), [" ".join(["9"] * 9)] * 9)
        self.assertNotIn("C = A x B", run.stdout)

    def test_interactive_accepts_multiple_inputs(self):
        first = encode([[1, 2], [3, 4]], [[5, 6], [7, 8]])
        second = encode([[3]], [[4]])
        run = self.run_program("interactive", input=first + second + "q\n")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.count("C = A x B"), 2)
        self.assertEqual(run.stdout.count("Results agree"), 2)

    def test_interactive_recovers_from_invalid_size(self):
        run = self.run_program("interactive", input="0\n" + encode([[2]], [[3]]) + "q\n")
        self.assertEqual(run.returncode, 0)
        self.assertIn("Error:", run.stdout)
        self.assertIn("Results agree", run.stdout)

    def test_invalid_files(self):
        path = self.directory / "bad.txt"
        for text in ("", "0\n", "2\n1 2\n3 4\n5 6\n", "1\n0\n2\n",
                     "1\n-1\n2\n", "1\n1\n2\n3\n", "1\n1 2\n3\n", "1\n1.5\n2\n"):
            path.write_text(text)
            run = self.run_program("file", "--input", path)
            self.assertNotEqual(run.returncode, 0, text)
            self.assertIn("Error:", run.stderr)

    def test_integer_overflow_is_reported(self):
        path = self.input_file([[9223372036854775807]], [[2]])
        run = self.run_program("file", "--input", path)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("overflow", run.stderr)

    def test_invalid_cutoff_is_reported(self):
        path = self.input_file([[1, 2], [3, 4]], [[5, 6], [7, 8]])
        run = self.run_program("file", "--input", path, "--method", "hybrid", "--cutoff", 3)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn("power of two", run.stderr)

    def test_animation_records_real_operations(self):
        a = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
        b = [[9, 8, 7], [6, 5, 4], [3, 2, 1]]
        source = self.input_file(a, b)
        for method in ("direct", "strassen", "recursive", "hybrid", "hybrid-recursive"):
            destination = self.directory / f"{method}.json"
            run = self.run_program("trace", "--input", source, "--output", destination,
                                   "--method", method, "--cutoff", 2)
            self.assertEqual(run.returncode, 0, run.stderr)
            data = json.loads(destination.read_text())
            self.assertEqual([[int(v) for v in row] for row in data["result"]], reference(a, b))
            additions = multiplications = 0
            for event in data["events"]:
                kind = event["kind"]
                x, y, value = map(int, (event["left"], event["right"], event["value"]))
                if kind == "multiply":
                    multiplications += 1
                    self.assertEqual(x * y, value)
                elif kind in ("add", "accumulate"):
                    additions += 1
                    self.assertEqual(x + y, value)
                elif kind == "subtract":
                    additions += 1
                    self.assertEqual(x - y, value)
                self.assertEqual((event["additions"], event["multiplications"]), (additions, multiplications))
            self.assertEqual((data["additions"], data["multiplications"]), (additions, multiplications))
            self.assertEqual(data["events"][-1]["kind"], "done")
            self.assertGreater(data["kernel_seconds"], 0)

    def test_benchmark_has_actual_repetitions(self):
        run = self.run_program("bench", "--n", 1, "--method", "strassen", "--min-ms", 10, "--trials", 3)
        self.assertEqual(run.returncode, 0, run.stderr)
        data = json.loads(run.stdout)
        self.assertEqual((data["additions"], data["multiplications"]), (0, 1))
        self.assertEqual(len(data["trial_seconds"]), 3)
        self.assertEqual(data["seconds"], sorted(data["trial_seconds"])[1])
        for seconds, repetitions in zip(data["trial_seconds"], data["repetitions"]):
            self.assertGreater(repetitions, 1)
            self.assertGreaterEqual(seconds * repetitions, .01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
