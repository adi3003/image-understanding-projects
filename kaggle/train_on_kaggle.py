"""Train the leaf model of plant-disease in a free Kaggle notebook (GPU T4, internet on). No login, no key, no payment.

    python kaggle/train_on_kaggle.py             about 30 minutes, with the downloads
    python kaggle/train_on_kaggle.py --trial     2 minutes of training, to see that everything works

It writes plant-disease/weights/ (best.pt, results.json) and plant-disease/samples/, and packs them into
trained-weights.zip. Unzip that file over the repository and the app is ready. The other four projects need no training.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent.parent
if not os.access(ROOT, os.W_OK):     # Kaggle datasets are read-only, and the training writes next to train.py
    copy = Path("/kaggle/working") / ROOT.name
    shutil.copytree(ROOT, copy, dirs_exist_ok=True)      # copy again each time, so new code is used
    ROOT = copy
PROJECT = ROOT / "plant-disease"
OUTPUT = ROOT / "kaggle_output"


def train(options: list[str]) -> bool:
    """Run train.py. Its progress lines are printed, everything else goes into a log file."""
    log = OUTPUT / "train-plant-disease.txt"
    process = subprocess.Popen(
        [sys.executable, "-u", "train.py", *options], cwd=PROJECT, env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
    )
    with open(log, "w", encoding="utf-8") as file:
        for line in process.stdout:
            file.write(line)
            if line.startswith("["):     # written by say() in training_data.py
                print(line.rstrip(), flush=True)
    if process.wait():
        print(f"The training failed. The end of its log:\n{log.read_text(encoding='utf-8')[-4000:]}", flush=True)
        return False
    return True


def pack() -> Path:
    folder = Path("/kaggle/working") if Path("/kaggle/working").exists() else ROOT
    target = folder / "trained-weights.zip"
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for part in ("weights", "samples"):
            for path in sorted((PROJECT / part).glob("*.*")):
                archive.write(path, path.relative_to(ROOT))
        archive.write(OUTPUT / "train-plant-disease.txt", "logs/train-plant-disease.txt")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", action="store_true", help="a very short training, only to test the code")
    parser.add_argument("--skip-install", action="store_true")
    arguments = parser.parse_args()
    started = time.time()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not arguments.skip_install:
        print("Installing the packages", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")], check=True, stdout=subprocess.DEVNULL)
    gpu = subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.is_available())"], capture_output=True, text=True).stdout.strip()
    if gpu != "True":
        print("No GPU found. In Kaggle choose Settings, Accelerator, GPU T4.\nFINISHED WITH ERRORS")
        sys.exit(1)
    good = train(["--trial"] if arguments.trial else [])
    if good:
        print("Saved:", pack())
    print(f"Total: {(time.time() - started) / 60:.0f} minutes")
    print("ALL DONE" if good else "FINISHED WITH ERRORS")
    sys.exit(0 if good else 1)


if __name__ == "__main__":
    main()
