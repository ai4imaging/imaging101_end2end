import ast
import unittest

from utils.code_editor import CodeEditor


class CodeEditorTests(unittest.TestCase):
    def test_replace_function_accepts_method_body_only_output(self):
        source = (
            "class Solver:\n"
            "    def __init__(\n"
            "        self,\n"
            "        pressure: float,\n"
            "    ) -> None:\n"
            "        pass\n"
        )
        body_only = (
            "self.pressure = float(pressure)\n"
            "        self.ready = True"
        )

        result = CodeEditor.replace_function(source, "__init__", body_only)

        ast.parse(result)
        self.assertIn("    def __init__(", result)
        self.assertIn("        self.pressure = float(pressure)", result)
        self.assertIn("        self.ready = True", result)
        self.assertNotIn("        pass", result)


if __name__ == "__main__":
    unittest.main()
