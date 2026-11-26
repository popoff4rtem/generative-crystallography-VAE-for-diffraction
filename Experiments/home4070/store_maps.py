"""Stream full float32 map batches to a lossless archive using the evaluation row order."""
import io
import json
from pathlib import Path
import zipfile
import numpy as np

class MapArchive:
    def __init__(self, folder, name, keys, materials):
        folder = Path(folder)
        folder.mkdir(exist_ok=True, parents=True)
        self.dest = folder/(name+".zip")
        self.part = self.dest.with_suffix(".part")
        self.file = zipfile.ZipFile(self.part,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=1)
        self.file.writestr("order.json",json.dumps(dict(keys=list(keys),materials=list(materials),
            values="Float32 probabilities in [0, 1], at original model resolution. NPY files contain contiguous minibatches, with the zero-based row offset in their filenames.")))
    def add(self, prefix, offset, values):
        buf=io.BytesIO()
        np.save(buf,values,allow_pickle=False)
        self.file.writestr(f"{prefix}/row-{offset:04d}.npy",buf.getbuffer())
    def finish(self):
        self.file.close()
        self.part.replace(self.dest)
