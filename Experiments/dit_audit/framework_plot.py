"""Compare the full cVAE's native and library denoising runs using their fixed validators."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main(folder):
    fig, axes=plt.subplots(1,3,figsize=(13,4.1),sharey=True,layout="constrained")
    cases=[("Свой DiT · исходный масштаб","",False),("Свой DiT · единичная дисперсия","-scaled",False),
           ("Diffusers · единичная дисперсия","",True)]
    for ax,(title,suffix,framework) in zip(axes,cases):
        for lab,name,color in [("Выборка z","sample","#305788"),("Среднее μ","mean","#cd612a")]:
            directory=("framework-" if framework else "")+name+suffix
            file="steps.csv" if framework else "validation.csv"
            df=pd.read_csv(folder/directory/file).dropna(subset=["val"])
            ax.plot(df.step,df.val,color=color,label=lab,lw=2)
            if framework:
                ax.scatter(df.step.iloc[-1],df.val.iloc[-1],color=color,s=17)
        ax.axhline(1,color="#7b7b7b",ls=":",lw=1,label="Нулевой прогноз")
        ax.set(title=title,xlabel="Шаг оптимизатора",yscale="log",ylim=(.04,3))
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18,which="both")
    axes[0].set_ylabel("MSE на фиксированной валидации")
    axes[2].legend(frameon=False,fontsize=9)
    fig.savefig(folder/"framework_comparison.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("folder",type=Path)
    main(parser.parse_args().folder)