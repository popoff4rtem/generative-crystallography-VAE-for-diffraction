"""Keep this run awake, collect the historical baseline, then evaluate the selected weights."""
import ctypes
from pathlib import Path
import subprocess
import sys
import time

def run(*args):
    module = "Experiments.home4070." + Path(args[0]).stem
    subprocess.run([sys.executable, "-u", "-m", module, *args[1:]], check=True)

if __name__ == "__main__":
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        root = Path("run4070")
        if not (root/"evaluation/paper.json").exists():
            run("measure.py","paper")
        while not (root/"latents_val.pt").exists():
            time.sleep(15)
        # export writes train/test/val; wait for the training process to finish writing the final file.
        for _ in range(3):
            size = (root/"latents_val.pt").stat().st_size
            time.sleep(3)
            if size and size == (root/"latents_val.pt").stat().st_size:
                break
        run("select_decoder.py")
        if not (root/"diffusion-selection.json").exists():
            run("train_diffusion.py")
        run("measure.py","joint","decoder","dit")
        run("measure.py","figures")
        print("COMPLETE",flush=True)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
