"""Offline guards. The temporary directory has no interpreter or upload plan."""
import subprocess
import unittest
from pathlib import Path


class LaunchGuards(unittest.TestCase):
    def test_adapter_required_before_staging(self):
        from tempfile import TemporaryDirectory

        launcher = Path(__file__).resolve().parents[1] / "cloud/launch.sh"
        for mode in ("pilot", "grpo"):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                result = subprocess.run(
                    ["/bin/bash", str(launcher), mode], cwd=tmp,
                    env={"POD": "example", "HOURLY": "1", "SPENT": "0", "PATH": tmp},
                    capture_output=True, text=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("SFT_RUN", result.stderr)
                self.assertFalse((Path(tmp) / "runs").exists())

    def test_documented_credentials_match_launcher(self):
        cloud = Path(__file__).resolve().parents[1] / "cloud"
        init = (cloud / "launch.sh").read_text().split("local init='")[1].split("'")[0]
        self.assertIn("ssh qf-pod '" + init, (cloud / "README.md").read_text())
        for env, success in [({}, False), ({"RUNPOD_API_KEY": "fake"}, False),
                             ({"RUNPOD_POD_ID": "id", "RUNPOD_API_KEY": "fake"}, True)]:
            result = subprocess.run(
                ["/bin/bash", "-c", init.replace("/etc/rp_environment", "/dev/null")],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode == 0, success)
            self.assertNotIn("fake", result.stdout + result.stderr)
