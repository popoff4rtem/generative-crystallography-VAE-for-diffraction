"""Tabulate the fixed split across simulation conditions without changing row assignments."""
import argparse
import json
from pathlib import Path

import pandas as pd


def main(args):
    data=pd.read_pickle(args.data)
    manifest=pd.read_csv(args.manifest)
    recorded=data.iloc[manifest.row.to_numpy()].reset_index(drop=True)
    if not (manifest.crystal==recorded.Crystal).all() or not (manifest.stats==recorded.Stats).all():
        raise ValueError("The manifest refers to different simulation rows")
    table=manifest.assign(pulse_us=recorded["Pulce duration"])
    out=Path(args.manifest).parent
    count=table.pivot_table(index=["pulse_us","stats"],columns="split",values="key",
                            aggfunc="count",fill_value=0)
    count.to_csv(out/"split_by_pulse_stats.csv")
    summary={"full_rows":len(data),"full_shape":list(data.Matrix.iloc[0].shape),"full_classes":int(data.Crystal.nunique()),
             "selected_rows":len(table),"unique_matrix_sha256":int(table.key.nunique()),
             "strata":["crystal","stats"],"split_counts":table.split.value_counts().to_dict(),
             "n_pulse":int(count.index.get_level_values(0).nunique()),
             "all_pulses_in_each_split":all(len(g.pulse_us.unique())==table.pulse_us.nunique() for _,g in table.groupby("split")),
             "range_per_cell_across_count_and_pulse":{k:[int(v.min()),int(v.max())] for k,v in count.items()}}
    (out/"split_audit.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(summary)


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("--data",required=True)
    p.add_argument("--manifest",default="results/square/manifest.csv")
    main(p.parse_args())