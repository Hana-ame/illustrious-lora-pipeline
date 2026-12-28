#!/usr/bin/env python3
"""Resume-pipeline regression tests (no GPU required).

Run on Linux/WSL/AutoDL (requires bash + Pillow):
  python3 tests/test_resume_pipeline.py -v

Covers:
  - safetensors checkpoint header/offset/epoch validation
  - accelerate state dir completeness (train_state.json + model/optimizer/scheduler/RNG)
  - image decode/size validation in check_dir_complete.py and check_sweep_cartesian.py
  - orchestrator fresh run, partial sample repair, SKIP_TRAIN, checkpoint restore
  - state corruption after backup -> restore .prev -> retry current epoch
  - LR_SCHEDULER guard
"""
import fcntl
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = PROJECT_ROOT / "scripts"
PY = sys.executable


def write_torch_zip(path: Path, payload: bytes = b"state") -> None:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", payload)


def write_safetensors(path: Path, epoch=None, data_len=256, metadata_extra=None, bad_offsets=False):
    # One F32 tensor named "t": 64 floats = 256 bytes.
    shape = [data_len // 4]
    end = data_len + (4 if bad_offsets else 0)
    header = {"t": {"dtype": "F32", "shape": shape, "data_offsets": [0, end]}}
    meta = dict(metadata_extra or {})
    if epoch is not None:
        meta["ss_epoch"] = str(epoch)
    if meta:
        header["__metadata__"] = meta
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * data_len)


def write_state(state_dir: Path, epoch: int, corruption=None):
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "train_state.json").write_text(
        json.dumps({"current_epoch": epoch, "current_step": 435}), encoding="utf-8"
    )
    write_safetensors(state_dir / "model.safetensors", epoch=None)
    write_torch_zip(state_dir / "optimizer.bin")
    write_torch_zip(state_dir / "scheduler.bin")
    write_torch_zip(state_dir / "random_states_0.pkl")
    if corruption == "missing_optimizer":
        (state_dir / "optimizer.bin").unlink()
    elif corruption == "bad_optimizer":
        (state_dir / "optimizer.bin").write_bytes(b"PK\x03\x04" + b"x" * 100)
    elif corruption == "truncated_model":
        p = state_dir / "model.safetensors"
        p.write_bytes(p.read_bytes()[:-10])
    elif corruption == "bad_epoch":
        (state_dir / "train_state.json").write_text(
            json.dumps({"current_epoch": True, "current_step": 435}), encoding="utf-8"
        )


def make_png(path: Path, size=(64, 96), color="white"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="resume_unit_"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_py(self, script, *args):
        return subprocess.run(
            [PY, str(SCRIPTS / script), *map(str, args)],
            capture_output=True, text=True,
        )

    def test_checkpoint_validation(self):
        good = self.tmp / "good.safetensors"
        write_safetensors(good, epoch=1)
        self.assertEqual(self.run_py("check_epoch_artifact.py", "checkpoint", good, "--epoch", "1").returncode, 0)
        self.assertNotEqual(self.run_py("check_epoch_artifact.py", "checkpoint", good, "--epoch", "2").returncode, 0)

        trunc = self.tmp / "trunc.safetensors"
        data = good.read_bytes()
        trunc.write_bytes(data[:-10])
        self.assertNotEqual(self.run_py("check_epoch_artifact.py", "checkpoint", trunc, "--epoch", "1").returncode, 0)

        bad_off = self.tmp / "bad_off.safetensors"
        write_safetensors(bad_off, epoch=1, bad_offsets=True)
        self.assertNotEqual(self.run_py("check_epoch_artifact.py", "checkpoint", bad_off, "--epoch", "1").returncode, 0)

        bad_meta = self.tmp / "bad_meta.safetensors"
        write_safetensors(bad_meta, epoch=None, metadata_extra={"ss_epoch": True})
        self.assertNotEqual(self.run_py("check_epoch_artifact.py", "checkpoint", bad_meta, "--epoch", "1").returncode, 0)

    def test_state_validation(self):
        good = self.tmp / "state_good"
        write_state(good, 2)
        res = self.run_py("check_epoch_artifact.py", "state", good)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(res.stdout.strip(), "2")

        for corruption in ("missing_optimizer", "bad_optimizer", "truncated_model", "bad_epoch"):
            d = self.tmp / f"state_{corruption}"
            write_state(d, 2, corruption=corruption)
            self.assertNotEqual(
                self.run_py("check_epoch_artifact.py", "state", d).returncode, 0,
                f"state corruption {corruption} should fail validation",
            )

    def test_image_validation(self):
        prompts = self.tmp / "prompts.txt"
        prompts.write_text(
            "# test table\n1girl --d 1101 --w 64 --h 96\n1girl --d 1102 --w 64 --h 96\n",
            encoding="utf-8",
        )
        d = self.tmp / "imgs"
        make_png(d / "mock_1101.png")
        make_png(d / "mock_1102.png")
        res = self.run_py("check_dir_complete.py", d, "--prompts", prompts, "--quiet")
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

        # truncated/corrupt image with a valid filename must not be skipped
        (d / "mock_1101.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"broken")
        self.assertNotEqual(self.run_py("check_dir_complete.py", d, "--prompts", prompts, "--quiet").returncode, 0)

        # wrong size
        make_png(d / "mock_1101.png", size=(32, 32))
        self.assertNotEqual(self.run_py("check_dir_complete.py", d, "--prompts", prompts, "--quiet").returncode, 0)

        # zero-byte file
        (d / "mock_1101.png").write_bytes(b"")
        self.assertNotEqual(self.run_py("check_dir_complete.py", d, "--prompts", prompts, "--quiet").returncode, 0)

    def test_sweep_checker_corrupt(self):
        prompts = self.tmp / "prompts.txt"
        prompts.write_text(
            "1girl --d 1101 --w 64 --h 96\n1girl --d 1102 --w 64 --h 96\n",
            encoding="utf-8",
        )
        root = self.tmp / "samples"
        for seed in (1101, 1102):
            make_png(root / "epoch_00_baseline" / f"mock_{seed}.png")
            for w in ("w_0.20", "w_1.00"):
                make_png(root / "epoch_01" / "weights" / w / f"mock_{seed}.png")
        args = ["--prompts", prompts, "--weights", "0.2 1.0", "--epochs", "1", "--json", "-"]
        res = self.run_py("check_sweep_cartesian.py", root, *args)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

        (root / "epoch_01" / "weights" / "w_1.00" / "mock_1102.png").write_bytes(b"broken")
        res = self.run_py("check_sweep_cartesian.py", root, *args)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("corrupt=1", res.stdout)


class OrchestratorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="resume_orch_"))
        self.proj = self.tmp / "proj"
        (self.proj / "scripts").mkdir(parents=True)
        (self.proj / "configs").mkdir(parents=True)
        for name in (
            "run_epoch_comparison.sh",
            "generate_weight_sweep.sh",
            "check_dir_complete.py",
            "check_sweep_cartesian.py",
            "check_epoch_artifact.py",
            "make_weight_grid.py",
            "make_epoch_grid.py",
        ):
            shutil.copy2(SCRIPTS / name, self.proj / "scripts" / name)

        # Small synthetic eval table so the mock renderer is fast.
        (self.proj / "configs" / "eval_prompts.txt").write_text(
            "# synthetic prompts\n"
            "1girl, white dress --d 1101 --w 64 --h 96\n"
            "1girl, red ribbon --d 1102 --w 64 --h 96\n",
            encoding="utf-8",
        )
        (self.proj / "configs" / "train.env").write_text(
            'OUTPUT_DIR="${OUTPUT_DIR:-$PROJECT_DIR/outputs/lora}"\n'
            'OUTPUT_NAME="${OUTPUT_NAME:-mock_lora}"\n'
            'LR_SCHEDULER="${LR_SCHEDULER:-constant}"\n'
            'WEIGHT_SWEEP="${WEIGHT_SWEEP:-0.2 1.0}"\n'
            'WEIGHT_SWEEP_PROMPTS="${WEIGHT_SWEEP_PROMPTS:-$PROJECT_DIR/configs/eval_prompts.txt}"\n'
            'REFERENCE_LORA_MULTIPLIER="${REFERENCE_LORA_MULTIPLIER:-1.0}"\n',
            encoding="utf-8",
        )
        (self.proj / "scripts" / "train_anima_lora.sh").write_text(
            '#!/usr/bin/env bash\n'
            'set -euo pipefail\n'
            'ROOT="$(cd "$(dirname "$0")/.." && pwd)"\n'
            'cd "$ROOT"\n'
            'PROJECT_DIR="$ROOT"\n'
            'source "$ROOT/configs/train.env"\n'
            'export OUTPUT_DIR OUTPUT_NAME\n'
            'exec "${PYTHON_BIN:-python3}" "$ROOT/scripts/mock_train.py" "$@"\n',
            encoding="utf-8",
        )
        (self.proj / "scripts" / "generate_anima_samples.sh").write_text(
            '#!/usr/bin/env bash\n'
            'set -euo pipefail\n'
            'exec "${PYTHON_BIN:-python3}" "$(cd "$(dirname "$0")" && pwd)/mock_samples.py" "$@"\n',
            encoding="utf-8",
        )
        self._write_mocks()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write_mocks(self):
        mock_train = r'''#!/usr/bin/env python3
import json, os, struct, sys, zipfile
from pathlib import Path

def write_zip(path, payload=b"state"):
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", payload)

def write_safetensors(path, epoch):
    header = {"t": {"dtype": "F32", "shape": [64], "data_offsets": [0, 256]}, "__metadata__": {"ss_epoch": str(epoch)}}
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 256)

def write_state(d, epoch, corrupt=False):
    d.mkdir(parents=True, exist_ok=True)
    (d / "train_state.json").write_text(json.dumps({"current_epoch": epoch, "current_step": 435}))
    write_safetensors(d / "model.safetensors", 0)
    write_zip(d / "optimizer.bin")
    write_zip(d / "scheduler.bin")
    write_zip(d / "random_states_0.pkl")
    if corrupt:
        (d / "optimizer.bin").write_bytes(b"PK\x03\x04" + b"x" * 50)

root = Path.cwd()
out = Path(os.environ["OUTPUT_DIR"])
name = os.environ["OUTPUT_NAME"]
epoch = int(os.environ["MAX_TRAIN_EPOCHS"])
resume = os.environ.get("RESUME", "")
calls = root / "train_calls.txt"
with calls.open("a") as f:
    f.write(f"initial={os.environ.get('INITIAL_EPOCH','')} max={epoch} resume={bool(resume)}\n")
state = out / f"{name}-state"
if os.environ.get("MOCK_CRASH_ON_EPOCH") == str(epoch):
    write_state(state, epoch, corrupt=True)
    sys.exit(137)
if os.environ.get("MOCK_FINAL_ONLY_ON_EPOCH") == str(epoch):
    # Simulate: final LoRA written (valid ss_epoch=e), but state write interrupted/corrupt.
    write_state(state, epoch, corrupt=True)
    write_safetensors(out / f"{name}.safetensors", epoch)
    sys.exit(137)
write_state(state, epoch)
write_safetensors(out / f"{name}.safetensors", epoch)
'''
        mock_samples = r'''#!/usr/bin/env python3
import os, re, sys
from pathlib import Path
from PIL import Image

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
prompts = os.environ.get("EVAL_PROMPTS") or str(Path.cwd() / "configs" / "eval_prompts.txt")
for line in Path(prompts).read_text(encoding="utf-8").splitlines():
    line = line.strip()
    if not line or line.startswith("#"):
        continue
    seed = int(re.search(r"--d\s+(\d+)", line).group(1))
    w = int(re.search(r"--w\s+(\d+)", line).group(1))
    h = int(re.search(r"--h\s+(\d+)", line).group(1))
    Image.new("RGB", (w, h), "white").save(out / f"mock_{seed}.png")
'''
        (self.proj / "scripts" / "mock_train.py").write_text(mock_train, encoding="utf-8")
        (self.proj / "scripts" / "mock_samples.py").write_text(mock_samples, encoding="utf-8")

    def run_orchestrator(self, **env_overrides):
        env = os.environ.copy()
        env["PYTHON_BIN"] = PY
        env["PYTHONPATH"] = ""
        env.update(env_overrides)
        return subprocess.run(
            ["bash", str(self.proj / "scripts" / "run_epoch_comparison.sh")],
            cwd=self.proj, env=env, capture_output=True, text=True, timeout=120,
        )

    def train_calls(self):
        p = self.proj / "train_calls.txt"
        return p.read_text(encoding="utf-8").splitlines() if p.exists() else []

    def samples_root(self):
        return self.proj / "outputs" / "samples"

    def test_fresh_then_repair_skip_and_restore_checkpoint(self):
        r = self.run_orchestrator(EPOCHS="2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(self.train_calls()), 2)
        sr = self.samples_root()
        report = json.loads((sr / "cartesian_report.json").read_text())
        self.assertTrue(report["passed"], report["summary"])
        self.assertEqual(report["summary"]["expected_cells"], 10)  # 2 baseline + 2*(2 weights * 2 seeds)
        self.assertTrue((self.proj / "outputs/lora/mock_lora-000001.safetensors").is_file())
        self.assertTrue((self.proj / "outputs/lora/mock_lora-000002.safetensors").is_file())
        self.assertTrue((sr / "epoch_00-02_compare.jpg").is_file())
        self.assertTrue((sr / "epoch_01" / "epoch_01_weight_sweep.jpg").is_file())
        self.assertTrue((sr / "epoch_02" / "epoch_02_weight_sweep.jpg").is_file())

        # Delete one sample and one baseline image: resume must not retrain but must repair them.
        (sr / "epoch_02" / "weights" / "w_0.20" / "mock_1102.png").unlink()
        (sr / "epoch_00_baseline" / "mock_1101.png").unlink()
        r = self.run_orchestrator(EPOCHS="2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(self.train_calls()), 2, "complete checkpoints must skip training")
        self.assertTrue((sr / "epoch_02" / "weights" / "w_0.20" / "mock_1102.png").is_file())
        self.assertTrue((sr / "epoch_00_baseline" / "mock_1101.png").is_file())
        report = json.loads((sr / "cartesian_report.json").read_text())
        self.assertTrue(report["passed"], report["summary"])

        # SKIP_TRAIN=1 must still regenerate missing sample dirs from existing checkpoints.
        shutil.rmtree(sr / "epoch_01" / "weights" / "w_1.00")
        r = self.run_orchestrator(EPOCHS="2", SKIP_TRAIN="1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(self.train_calls()), 2)
        self.assertTrue((sr / "epoch_01" / "weights" / "w_1.00" / "mock_1101.png").is_file())

        # Corrupt numbered checkpoint while valid unnumbered epoch-2 checkpoint exists: restore without retraining.
        ckpt = self.proj / "outputs/lora/mock_lora-000002.safetensors"
        ckpt.write_bytes(b"corrupted")
        r = self.run_orchestrator(EPOCHS="2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(self.train_calls()), 2)
        chk = subprocess.run(
            [PY, str(self.proj / "scripts/check_epoch_artifact.py"), "checkpoint", str(ckpt), "--epoch", "2"],
            capture_output=True, text=True,
        )
        self.assertEqual(chk.returncode, 0, chk.stderr)

    def test_state_backup_restores_after_mid_epoch_crash(self):
        r = self.run_orchestrator(EPOCHS="2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(self.train_calls()), 2)

        # Epoch 3 starts: backup state(epoch2) -> .prev, then mock crashes after half-writing state(epoch3).
        r = self.run_orchestrator(EPOCHS="3", MOCK_CRASH_ON_EPOCH="3")
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(len(self.train_calls()), 3)
        prev = self.proj / "outputs/lora/mock_lora-state.prev"
        chk_prev = subprocess.run(
            [PY, str(self.proj / "scripts/check_epoch_artifact.py"), "state", str(prev)],
            capture_output=True, text=True,
        )
        self.assertEqual(chk_prev.returncode, 0, chk_prev.stderr)
        self.assertEqual(chk_prev.stdout.strip(), "2")

        # Rerun: state dir invalid -> restore .prev atomically -> retrain epoch 3.
        r = self.run_orchestrator(EPOCHS="3")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        calls = self.train_calls()
        self.assertEqual(len(calls), 4, calls)
        self.assertIn("max=3 resume=True", calls[-1])
        state = self.proj / "outputs/lora/mock_lora-state"
        chk_state = subprocess.run(
            [PY, str(self.proj / "scripts/check_epoch_artifact.py"), "state", str(state)],
            capture_output=True, text=True,
        )
        self.assertEqual(chk_state.returncode, 0, chk_state.stderr)
        self.assertEqual(chk_state.stdout.strip(), "3")
        self.assertIn("restoring backup state epoch=2", (self.samples_root() / "pipeline.log").read_text())
        report = json.loads((self.samples_root() / "cartesian_report.json").read_text())
        self.assertTrue(report["passed"], report["summary"])

    def test_final_only_crash_does_not_skip_epoch(self):
        # A valid FINAL_UNNUM checkpoint alone must NOT let a non-SKIP_TRAIN run skip an epoch:
        # the state dir must also have advanced to epoch e, otherwise resume would dead-end later.
        r = self.run_orchestrator(EPOCHS="2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(len(self.train_calls()), 2)

        # Epoch 3: final LoRA epoch=3 is valid on disk, but state dir is corrupt (crash boundary).
        r = self.run_orchestrator(EPOCHS="4", MOCK_FINAL_ONLY_ON_EPOCH="3")
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(len(self.train_calls()), 3)
        final = self.proj / "outputs/lora/mock_lora.safetensors"
        chk_final = subprocess.run(
            [PY, str(self.proj / "scripts/check_epoch_artifact.py"), "checkpoint", str(final), "--epoch", "3"],
            capture_output=True, text=True,
        )
        self.assertEqual(chk_final.returncode, 0, chk_final.stderr)

        # Rerun: must restore prev state(2), retrain epoch 3, then continue epoch 4.
        r = self.run_orchestrator(EPOCHS="4")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        calls = self.train_calls()
        self.assertEqual(len(calls), 5, calls)
        self.assertIn("max=3 resume=True", calls[3])
        self.assertIn("max=4 resume=True", calls[4])
        report = json.loads((self.samples_root() / "cartesian_report.json").read_text())
        self.assertEqual(report["summary"]["expected_cells"], 18)  # 2 baseline + 4*(2*2)
        self.assertTrue(report["passed"], report["summary"])

    def test_lock_conflict_exit_75(self):
        # Lock-busy must use a dedicated exit code (75) so AutoDL wrapper never confuses it
        # with a training-validation failure (train_anima_lora.sh can exit 6).
        lock = self.proj / "outputs" / ".run_epoch_comparison.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("w") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            r = self.run_orchestrator(EPOCHS="1")
        self.assertEqual(r.returncode, 75, r.stdout + r.stderr)
        self.assertEqual(len(self.train_calls()), 0)

    def test_lr_scheduler_guard(self):
        r = self.run_orchestrator(EPOCHS="1", LR_SCHEDULER="cosine")
        self.assertEqual(r.returncode, 2)
        self.assertEqual(len(self.train_calls()), 0)
        self.assertIn("LR_SCHEDULER=constant", (self.samples_root() / "pipeline.log").read_text())

    def test_baseline_and_each_epoch_sheet_archived_before_next_epoch(self):
        sync_calls = self.proj / "sync_calls.txt"
        sync_stub = self.proj / "scripts" / "autodl_sync_outputs.sh"
        sync_stub.write_text(
            '#!/usr/bin/env bash\n'
            'set -euo pipefail\n'
            'ROOT="$(cd "$(dirname "$0")/.." && pwd)"\n'
            'S="$ROOT/outputs/samples"\n'
            'markers=""\n'
            '[[ -d "$S/epoch_00_baseline" ]] && markers="${markers}baseline "\n'
            '[[ -f "$S/epoch_01/epoch_01_weight_sweep.jpg" ]] && markers="${markers}epoch01_sheet "\n'
            '[[ -f "$S/epoch_02/epoch_02_weight_sweep.jpg" ]] && markers="${markers}epoch02_sheet "\n'
            'echo "SYNC ${markers:-empty}" >> "$ROOT/sync_calls.txt"\n',
            encoding="utf-8",
        )
        sync_stub.chmod(0o755)
        r = self.run_orchestrator(EPOCHS="2", AUTODL_SYNC_AFTER_EPOCH="1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(
            sync_calls.read_text(encoding="utf-8").splitlines(),
            [
                "SYNC baseline ",
                "SYNC baseline epoch01_sheet ",
                "SYNC baseline epoch01_sheet epoch02_sheet ",
                "SYNC baseline epoch01_sheet epoch02_sheet ",
            ],
        )

    def test_hf_upload_called_for_each_epoch_and_final_checkpoint(self):
        call_log = self.proj / "hf_upload_calls.txt"
        stub = self.proj / "scripts" / "upload_lora_to_hf.sh"
        stub.write_text(
            '#!/usr/bin/env bash\n'
            'set -euo pipefail\n'
            'ROOT="$(cd "$(dirname "$0")/.." && pwd)"\n'
            'printf "%s\\n" "$*" >> "$ROOT/hf_upload_calls.txt"\n',
            encoding="utf-8",
        )
        stub.chmod(0o755)
        r = self.run_orchestrator(EPOCHS="2", HF_UPLOAD_LORA="1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        lines = call_log.read_text(encoding="utf-8").splitlines()
        lora_dir = self.proj / "outputs" / "lora"
        self.assertEqual(
            lines,
            [
                "--check",
                str(lora_dir / "mock_lora-000001.safetensors"),
                str(lora_dir / "mock_lora-000002.safetensors"),
                str(lora_dir / "mock_lora.safetensors"),
            ],
        )

        # A failed upload must stop before samples are generated for that epoch (local checkpoint kept).
        stub.write_text(
            '#!/usr/bin/env bash\n'
            'set -euo pipefail\n'
            '[[ "$1" == "--check" ]] && exit 0\n'
            'echo "simulated upload failure: $1" >&2\n'
            'exit 4\n',
            encoding="utf-8",
        )
        stub.chmod(0o755)
        (self.proj / "outputs" / "samples").rename(self.proj / "outputs" / "samples_ok")
        (self.proj / "outputs" / "lora").rename(self.proj / "outputs" / "lora_ok")
        r = self.run_orchestrator(EPOCHS="1", HF_UPLOAD_LORA="1")
        self.assertEqual(r.returncode, 13, r.stdout + r.stderr)
        self.assertTrue((self.proj / "outputs" / "lora" / "mock_lora-000001.safetensors").is_file())
        self.assertFalse((self.proj / "outputs" / "samples" / "epoch_01").exists())
        self.assertIn("HuggingFace upload failed", (self.proj / "outputs" / "samples" / "pipeline.log").read_text())


class RankSweepTests(unittest.TestCase):
    """run_rank_sweep.sh: default 32/64/128 ranks, alpha=rank, lr=2e-5, isolated dirs."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="rank_sweep_"))
        self.proj = self.tmp / "proj"
        (self.proj / "scripts").mkdir(parents=True)
        (self.proj / "configs").mkdir(parents=True)
        shutil.copy2(SCRIPTS / "run_rank_sweep.sh", self.proj / "scripts" / "run_rank_sweep.sh")
        shutil.copy2(PROJECT_ROOT / "configs" / "train.env", self.proj / "configs" / "train.env")
        stub = self.proj / "scripts" / "run_epoch_comparison.sh"
        stub.write_text(
            '#!/usr/bin/env bash\n'
            'set -euo pipefail\n'
            'PROJECT_DIR="$PWD"\n'
            'source "$PWD/configs/train.env"\n'
            'echo "rank=${NETWORK_DIM}|alpha=${NETWORK_ALPHA}|lr=${LEARNING_RATE}|out=${OUTPUT_DIR}|name=${OUTPUT_NAME}|samples=${SAMPLES_ROOT}|epochs=${EPOCHS}|save_precision=${SAVE_PRECISION}" >> "$PWD/rank_calls.txt"\n',
            encoding="utf-8",
        )

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_sweep(self, **env_overrides):
        env = os.environ.copy()
        env["PYTHONPATH"] = ""
        env.update(env_overrides)
        return subprocess.run(
            ["bash", str(self.proj / "scripts" / "run_rank_sweep.sh")],
            cwd=self.proj, env=env, capture_output=True, text=True, timeout=30,
        )

    def test_default_rank_order_and_isolated_paths(self):
        r = self.run_sweep(EPOCHS="10")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        lines = (self.proj / "rank_calls.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3, lines)
        for line, rank in zip(lines, (32, 64, 128)):
            root = self.proj / "outputs" / "rank_sweep" / f"rank_{rank}"
            self.assertEqual(
                line,
                f"rank={rank}|alpha={rank}|lr=2e-5|out={root / 'lora'}|"
                f"name=tsukiyo_style_anima_v1_r{rank}|samples={root / 'samples'}|"
                "epochs=10|save_precision=bf16",
            )

    def test_rank_subset_and_validation(self):
        r = self.run_sweep(RANKS="64 128", EPOCHS="2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        lines = (self.proj / "rank_calls.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual([line.split("|")[0] for line in lines], ["rank=64", "rank=128"])
        self.assertTrue(all("|epochs=2|" in line for line in lines))

        for bad in ("32 32", "32 foo", "0", "-4"):
            with self.subTest(bad=bad):
                before = (self.proj / "rank_calls.txt").read_text(encoding="utf-8")
                r = self.run_sweep(RANKS=bad)
                self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
                self.assertEqual((self.proj / "rank_calls.txt").read_text(encoding="utf-8"), before)


class SyncTests(unittest.TestCase):
    """autodl_sync_outputs.sh: mirror outputs, keep state dirs local, enforce 20GB budget guard."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="sync_"))
        self.proj = self.tmp / "proj"
        scripts = self.proj / "scripts"
        scripts.mkdir(parents=True)
        for name in ("autodl_sync_outputs.sh", "autodl_env.sh"):
            shutil.copy2(SCRIPTS / name, scripts / name)
        out = self.proj / "outputs" / "rank_sweep" / "rank_32"
        (out / "lora" / "tsukiyo_style_anima_v1_r32-state").mkdir(parents=True)
        (out / "lora" / "tsukiyo_style_anima_v1_r32-state" / "optimizer.bin").write_bytes(b"x" * 2048)
        (out / "lora" / "tsukiyo_style_anima_v1_r32-000001.safetensors").write_bytes(b"w" * 512)
        (out / "samples" / "epoch_01").mkdir(parents=True)
        (out / "samples" / "epoch_01" / "img.png").write_bytes(b"p" * 256)
        self.fs = self.tmp / "fs"
        self.fs.mkdir()
        (self.fs / "anima-base.safetensors").write_bytes(b"m" * 100)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_sync(self, **env_overrides):
        env = os.environ.copy()
        env["AUTODL_FS_DIR"] = str(self.fs)
        env["AUTODL_FS_BUDGET_GB"] = "1"
        env["AUTODL_ALLOW_NON_LOCAL"] = "1"
        env.update(env_overrides)
        return subprocess.run(
            ["bash", str(self.proj / "scripts" / "autodl_sync_outputs.sh")],
            cwd=self.proj, env=env, capture_output=True, text=True, timeout=60,
        )

    def test_mirror_excludes_state_and_keeps_checkpoints_samples(self):
        r = self.run_sync()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        dest = self.fs / "tsukiyo_outputs" / "rank_sweep" / "rank_32"
        self.assertTrue((dest / "lora" / "tsukiyo_style_anima_v1_r32-000001.safetensors").is_file())
        self.assertTrue((dest / "samples" / "epoch_01" / "img.png").is_file())
        self.assertFalse((dest / "lora" / "tsukiyo_style_anima_v1_r32-state").exists())

    def test_mirror_excludes_lora_when_hf_upload_enabled(self):
        r = self.run_sync(AUTODL_SYNC_LORAS="0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        dest = self.fs / "tsukiyo_outputs" / "rank_sweep" / "rank_32"
        self.assertFalse((dest / "lora" / "tsukiyo_style_anima_v1_r32-000001.safetensors").exists())
        self.assertTrue((dest / "samples" / "epoch_01" / "img.png").is_file())
        self.assertTrue((self.proj / "outputs" / "rank_sweep" / "rank_32" / "lora" / "tsukiyo_style_anima_v1_r32-000001.safetensors").is_file())
        self.assertIn("LoRA *.safetensors excluded", r.stdout)

    def test_budget_guard_aborts_before_copy(self):
        r = self.run_sync(AUTODL_FS_BUDGET_GB="0.0000001")  # 100 bytes budget
        self.assertEqual(r.returncode, 12, r.stdout + r.stderr)
        self.assertIn("quota check", r.stdout)
        dest = self.fs / "tsukiyo_outputs" / "rank_sweep" / "rank_32" / "lora"
        self.assertFalse((dest / "tsukiyo_style_anima_v1_r32-000001.safetensors").exists())


class HfUploadTests(unittest.TestCase):
    """upload_lora_to_hf.py: token resolution, remote path inference, verify + idempotent skip."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hf_upload_"))
        self.fake_pkg = self.tmp / "fake_pkg"
        self.fake_pkg.mkdir()
        (self.fake_pkg / "huggingface_hub.py").write_text(
            "import json, os\n"
            "class _File:\n"
            "    def __init__(self, path, size): self.path, self.size = path, size\n"
            "class HfApi:\n"
            "    def __init__(self, token=None): self.token = token\n"
            "    def _log(self, op, **kw):\n"
            "        with open(os.environ['FAKE_HF_LOG'], 'a', encoding='utf-8') as f:\n"
            "            f.write(json.dumps({'op': op, 'token_present': bool(self.token), **kw}) + '\\n')\n"
            "    def create_repo(self, repo_id, repo_type=None, private=None, exist_ok=False):\n"
            "        self._log('create_repo', repo_id=repo_id, repo_type=repo_type, private=private)\n"
            "    def get_paths_info(self, repo_id, paths, repo_type=None):\n"
            "        p = os.environ.get('FAKE_HF_STATE')\n"
            "        if not p or not os.path.exists(p): return []\n"
            "        state = json.load(open(p, encoding='utf-8'))\n"
            "        return [_File(x, state[x]) for x in paths if x in state]\n"
            "    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type=None, commit_message=None):\n"
            "        size = os.path.getsize(path_or_fileobj)\n"
            "        self._log('upload_file', repo_id=repo_id, path_in_repo=path_in_repo, size=size)\n"
            "        p = os.environ['FAKE_HF_STATE']\n"
            "        state = json.load(open(p, encoding='utf-8')) if os.path.exists(p) else {}\n"
            "        state[path_in_repo] = size\n"
            "        json.dump(state, open(p, 'w', encoding='utf-8'))\n",
            encoding="utf-8",
        )
        self.lora = self.tmp / "outputs" / "rank_sweep" / "rank_128" / "lora" / "tsukiyo_style_anima_v1_r128-000001.safetensors"
        self.lora.parent.mkdir(parents=True)
        self.lora.write_bytes(b"l" * 256)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_upload(self, *args, extra_env=None):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(self.fake_pkg)
        env["FAKE_HF_LOG"] = str(self.tmp / "calls.jsonl")
        env["FAKE_HF_STATE"] = str(self.tmp / "state.json")
        fake_home = self.tmp / "home"
        fake_home.mkdir(exist_ok=True)
        env["HOME"] = str(fake_home)
        for key in ("HF_HOME", "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_TOKEN_FILE"):
            env.pop(key, None)
        env.update(extra_env or {})
        return subprocess.run(
            [PY, str(SCRIPTS / "upload_lora_to_hf.py"), "--repo", "Hana-ame/anima-tsukiyo-lora",
             "--repo-type", "model", "--private", "1", *map(str, args)],
            capture_output=True, text=True, env=env, timeout=30,
        )

    def test_upload_path_token_never_printed_and_idempotent_skip(self):
        token = "hf_TEST_SECRET_DO_NOT_PRINT"
        res = self.run_upload(self.lora, extra_env={"HF_TOKEN": token})
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertNotIn(token, res.stdout + res.stderr)
        ops = [json.loads(line) for line in (self.tmp / "calls.jsonl").read_text().splitlines()]
        self.assertEqual(ops[0]["op"], "create_repo")
        self.assertEqual(ops[1]["op"], "upload_file")
        self.assertEqual(ops[1]["path_in_repo"], "rank_128/tsukiyo_style_anima_v1_r128-000001.safetensors")
        self.assertEqual(ops[1]["size"], 256)
        self.assertTrue(ops[0]["token_present"])

        # Second run via HF_TOKEN_FILE: remote size matches, so upload_file is skipped.
        (self.tmp / "calls.jsonl").unlink()
        token_file = self.tmp / "hf_token"
        token_file.write_text(token + "\n", encoding="utf-8")
        res = self.run_upload(self.lora, extra_env={"HF_TOKEN_FILE": str(token_file)})
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        self.assertIn("already uploaded", res.stdout)
        ops = [json.loads(line) for line in (self.tmp / "calls.jsonl").read_text().splitlines()]
        self.assertEqual([o["op"] for o in ops], ["create_repo"])
        self.assertNotIn(token, res.stdout + res.stderr)

    def test_check_requires_token(self):
        res = self.run_upload("--check")
        self.assertEqual(res.returncode, 2)
        self.assertIn("no HuggingFace token found", res.stderr)


class WrapperSignalTests(unittest.TestCase):
    """AutoDL wrapper signal handling: signals must not look like success (rc=0)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="wrapper_signal_"))
        self.proj = self.tmp / "proj"
        scripts = self.proj / "scripts"
        scripts.mkdir(parents=True)
        for name in ("autodl_run_epoch_comparison.sh", "autodl_env.sh", "run_rank_sweep.sh"):
            shutil.copy2(SCRIPTS / name, scripts / name)
        (self.proj / "configs").mkdir(parents=True, exist_ok=True)
        (self.proj / "configs" / "train.env").write_text(
            'OUTPUT_NAME="${OUTPUT_NAME:-mock_lora}"\n'
            'LEARNING_RATE="${LEARNING_RATE:-2e-5}"\n'
            'RANKS="${RANKS:-32 64 128}"\n',
            encoding="utf-8",
        )
        self.marker = self.tmp / "shutdown_called"
        fake_shutdown = self.tmp / "fake_shutdown.sh"
        fake_shutdown.write_text(
            "#!/usr/bin/env bash\n"
            f"echo called > \"{self.marker}\"\n"
        )
        fake_shutdown.chmod(0o755)
        wrapper = scripts / "autodl_run_epoch_comparison.sh"
        wrapper.write_text(wrapper.read_text().replace("/usr/bin/shutdown", str(fake_shutdown)))
        child = scripts / "run_epoch_comparison.sh"
        child.write_text("#!/usr/bin/env bash\nsleep 30\n")
        child.chmod(0o755)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run_and_signal(self, sig, extra_env):
        env = os.environ.copy()
        env.update({
            "AUTODL_ALLOW_NON_LOCAL": "1",
            "AUTODL_SYNC_AFTER_EPOCH": "0",
            "SKIP_DAEMON_WARN": "1",
        })
        env.update(extra_env)
        p = subprocess.Popen(
            ["bash", str(self.proj / "scripts" / "autodl_run_epoch_comparison.sh")],
            cwd=self.proj, env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            time.sleep(0.8)
            os.killpg(os.getpgid(p.pid), sig)
            return p.wait(timeout=5)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()

    def test_signal_is_failure_not_auto_shutdown_success(self):
        # Ctrl-C/SIGTERM/SIGHUP used to make Bash's EXIT trap see rc=0, which took the
        # AUTO_SHUTDOWN=1 success branch and shut the machine down. They must be failures.
        for sig, expected in ((signal.SIGINT, 130), (signal.SIGTERM, 143), (signal.SIGHUP, 129)):
            with self.subTest(sig=sig):
                if self.marker.exists():
                    self.marker.unlink()
                rc = self._run_and_signal(sig, {"AUTO_SHUTDOWN": "1"})
                self.assertEqual(rc, expected)
                self.assertFalse(self.marker.exists(), "AUTO_SHUTDOWN=1 must not fire on signal")

    def test_signal_typed_error_honors_auto_shutdown_on_error(self):
        rc = self._run_and_signal(signal.SIGINT, {"AUTO_SHUTDOWN_ON_ERROR": "1"})
        self.assertEqual(rc, 130)
        self.assertTrue(self.marker.exists(), "SIGINT with AUTO_SHUTDOWN_ON_ERROR=1 should stop billing")


if __name__ == "__main__":
    unittest.main(verbosity=2)