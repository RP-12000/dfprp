# DFPRP_TUNE helpers (no GPU needed):  python -m unittest salad/tests/test_tune.py -v
import os
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import salad_worker as sw  # noqa: E402


class Chunks(unittest.TestCase):
    def test_pieces_fit_and_join_back(self):
        text = ''.join(f'line {i} ' + 'x' * (i % 97) + '\n' for i in range(400)) + 'y' * 9000
        parts = sw.chunks(text, 3800)
        self.assertTrue(all(len(p) <= 3800 for p in parts))
        self.assertEqual(''.join(parts), text)
        self.assertEqual(sw.chunks('', 3800), [''])


class Tune(unittest.TestCase):
    def test_runs_script_with_exe_and_n(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = os.path.join(tmp, 'tune.sh')
            with open(script, 'w') as f:
                f.write('echo "args: $*"; echo "pwd: $(basename $PWD)"; exit 3\n')
            os.chmod(script, os.stat(script).st_mode | stat.S_IEXEC)
            os.environ['TUNE_SCRIPT'] = script
            try:
                d = sw.Dfprp('/opt/dfprp/dfprp', '0', [])
                out = sw.tune(d, tmp)
            finally:
                del os.environ['TUNE_SCRIPT']
            self.assertIn('(exit 3)', out)
            self.assertIn('args: /opt/dfprp/dfprp 4280021', out)
            self.assertIn('pwd: tune', out)


if __name__ == '__main__':
    unittest.main()
