"""Package only experiment outputs. Run from the training checkout on Windows."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import zipfile

root = Path("run4070")
assets = root / "release"
assets.mkdir(exist_ok=True)
def archive(name, files):
    files = sorted(files)
    if not files or any(not path.is_file() for path in files):
        raise FileNotFoundError(name)
    path = assets / (name + ".zip")
    part = path.with_suffix(".part")
    member_hashes = {}
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
        for file in files:
            with file.open("rb") as src, z.open(file.as_posix(), "w", force_zip64=True) as dst:
                h = hashlib.sha256()
                while block := src.read(4*1024*1024):
                    h.update(block)
                    dst.write(block)
                member_hashes[file.as_posix()] = h.hexdigest()
        z.writestr("MEMBER_SHA256.json", json.dumps(member_hashes,indent=2))
    os.replace(part,path)
    print(name,path.stat().st_size,flush=True)

p=argparse.ArgumentParser()
p.add_argument("phase",choices=["candidates","final"])
phase=p.parse_args().phase
if phase=="candidates":
    for pattern,n in [("screen",6),("finalist",2)]:
        files = list(root.glob(pattern+"_*.pt"))
        if len(files) != n:
            raise ValueError(f"{pattern}: expected {n} checkpoint files")
        archive(pattern+"-checkpoints",files)
else:
    archive("trained-models",[root/n for n in ["joint.pt","decoder.pt","dit.pt"]]+list(root.glob("dit-current.pt"))+list(root.glob("decoder_*.pt")))
    archive("posterior-latents",[root/("latents_"+s+".pt") for s in ["train","val","test"]])
    archive("diffraction-arrays",(root/"evaluation").glob("*.npz"))
    sums=[]
    for name in ["screen-checkpoints","finalist-checkpoints","trained-models","posterior-latents","diffraction-arrays","all-reconstructions",
                 *["all-generations-"+n for n in ("paper","joint","decoder","dit")]]:
        path=assets/(name+".zip")
        with path.open("rb") as f:
            sums.append(hashlib.file_digest(f,"sha256").hexdigest()+"  "+path.name)
    (assets/"SHA256SUMS.txt").write_text("\n".join(sums)+"\n",encoding="ascii")
