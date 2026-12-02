# GPU slots / NVIDIA MPS set-up (no GPU needed):  python -m unittest salad/tests/test_slots.py -v
import os
import shutil
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import salad_worker as sw  # noqa: E402


def script(path, body):
    with open(path, 'w') as f:
        f.write('#!/bin/sh\n' + body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
    return path


class Slots(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='slots-')
        self.calls = os.path.join(self.tmp, 'mps-calls')
        # a dfprp that prints the self-test residue (or a wrong one when WRONG is set), and records MPS variables
        self.exe = script(os.path.join(self.tmp, 'dfprp'),
                          'echo "x RES64 ${WRONG:-D6077DAFC085AB4C}"; echo "pipe=$CUDA_MPS_PIPE_DIRECTORY" >> '
                          + os.path.join(self.tmp, 'dfprp-env') + '\n')
        self.mps = script(os.path.join(self.tmp, 'mps'),
                          f'if [ "$1" = "-d" ]; then echo start >> {self.calls}; exit ${{MPS_EXIT:-0}}; fi\n'
                          f'read cmd; echo "$cmd" >> {self.calls}\n')
        self.saved = {k: os.environ.get(k) for k in ('GPU_SLOTS', 'GPU_MPS', 'MPS_CONTROL', 'MPS_EXIT', 'WRONG')}
        for k in self.saved:
            os.environ.pop(k, None)
        os.environ['MPS_CONTROL'] = self.mps

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def calls_made(self):
        return open(self.calls).read().split() if os.path.exists(self.calls) else []

    def setup(self, info):
        d = sw.Dfprp(self.exe, '0', [])
        return d, sw.setup_slots(d, os.path.join(self.tmp, 'work'), info)

    def test_auto_full_rate_fp64_gets_three_under_mps(self):
        d, (k, mps, text) = self.setup({'fp64_fast': True})
        self.assertEqual(k, 3, text)
        self.assertIsNotNone(mps)
        self.assertIn('3 at once: RES64 D6077DAFC085AB4C, D6077DAFC085AB4C, D6077DAFC085AB4C OK', text)
        self.assertTrue(d.env['CUDA_MPS_PIPE_DIRECTORY'].endswith(os.path.join('mps', 'pipe')))
        self.assertIn('pipe=' + d.env['CUDA_MPS_PIPE_DIRECTORY'], open(os.path.join(self.tmp, 'dfprp-env')).read())
        mps.stop()
        self.assertEqual(self.calls_made(), ['start', 'quit'])
        self.assertNotIn('CUDA_MPS_PIPE_DIRECTORY', d.env)

    def test_auto_other_gpu_one_slot_no_mps(self):
        d, (k, mps, text) = self.setup({'fp64_fast': False})
        self.assertEqual((k, mps), (1, None), text)
        self.assertEqual(self.calls_made(), [])

    def test_mps_cannot_start(self):
        os.environ['MPS_EXIT'] = '1'
        d, (k, mps, text) = self.setup({'fp64_fast': True})
        self.assertEqual((k, mps), (1, None), text)
        self.assertIn('MPS daemon exit 1', text)
        self.assertNotIn('CUDA_MPS_PIPE_DIRECTORY', d.env)

    def test_no_mps_binary(self):
        os.environ['MPS_CONTROL'] = os.path.join(self.tmp, 'missing')
        d, (k, mps, text) = self.setup({'fp64_fast': True})
        self.assertEqual((k, mps), (1, None), text)

    def test_check_under_mps_fails(self):
        os.environ['WRONG'] = '0123456789ABCDEF'
        d, (k, mps, text) = self.setup({'fp64_fast': True})
        self.assertEqual((k, mps), (1, None), text)
        self.assertIn('check under MPS failed', text)
        self.assertEqual(self.calls_made(), ['start', 'quit'])
        self.assertNotIn('CUDA_MPS_PIPE_DIRECTORY', d.env)

    def test_opencl_backend_no_mps(self):
        d = sw.Dfprp(self.exe, '0', [])
        d.env['DFPRP_BACKEND'] = 'opencl'
        k, mps, text = sw.setup_slots(d, os.path.join(self.tmp, 'work'), {'fp64_fast': True})
        self.assertEqual((k, mps), (1, None), text)
        self.assertIn('OpenCL', text)

    def test_explicit_numbers(self):
        os.environ['GPU_SLOTS'] = '2'
        d, (k, mps, text) = self.setup({'fp64_fast': False})
        self.assertEqual(k, 2, text)
        mps.stop()
        os.environ['GPU_SLOTS'] = '1'
        d, (k, mps, text) = self.setup({'fp64_fast': True})
        self.assertEqual((k, mps), (1, None), text)
        os.environ['GPU_SLOTS'] = '2'
        os.environ['GPU_MPS'] = 'off'
        d, (k, mps, text) = self.setup({'fp64_fast': True})
        self.assertEqual((k, mps), (2, None), text)


if __name__ == '__main__':
    unittest.main()
