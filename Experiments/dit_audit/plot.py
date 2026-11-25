"""Render curves from optimizer-step CSV logs and the original notebook output."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main(folder):
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False})
    history_dir = folder if (folder/"archived_curve.csv").is_file() else Path("results/dit")
    hist = pd.read_csv(history_dir/"archived_curve.csv")
    fig, axes = plt.subplots(1,2,figsize=(11,4),width_ratios=(1,1))
    ax = axes[0]
    a = np.cumprod(1-np.linspace(.0001,.02,700))
    ax.plot(hist.iloc[:,1],hist.iloc[:,2],color="#276676",label="Сохранённая ошибка обучения")
    ax.axhline(a.mean(),color="#a13c12",ls="--",label="Расчёт для N(0, I)")
    if (history_dir/"historical_posterior.json").is_file():
        real=json.loads((history_dir/"historical_posterior.json").read_text())
        ax.axhline(real["oracle_expected_epsilon_mse_all_700_t"],color="#3c435f",ls=":",
                   label="Нижняя граница по старому cVAE")
    ax.set(xlabel="Шаг оптимизатора",ylabel="MSE предсказания ε",title="Исходный DiT · прямоугольный латент")
    ax.legend(fontsize=8)
    ax=axes[1]
    for label,color in (("sample","#284a87"),("mean","#d25f18")):
        p=folder/label/"validation.csv"
        if not p.is_file():
            continue
        df=pd.read_csv(p)
        ax.plot(df.step,df.val,marker=".",color=color,label=("Выборка z" if label=="sample" else "Среднее μ"))
        if label=="sample":
            ax.axhline(df.zero.iloc[-1],ls=":",color="gray",label="Нулевое предсказание")
    ax.set(xlabel="Шаг оптимизатора",title="Квадратный DiT · фиксированная валидация",ylabel="MSE предсказания ε")
    if ax.lines:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder/"plateau.png",dpi=170)
    plt.close(fig)
    files=[(name, folder/name/"validation.csv") for name in ("fixed","random-noise","random-time","sample","mean")]
    if all(p.is_file() for _,p in files):
        fig, axes=plt.subplots(1,2,figsize=(11,4.2))
        for name,p in files[:3]:
            df=pd.read_csv(p)
            axes[0].plot(df.step,df.fixed_triple_mse,label=name)
        axes[0].set(xlabel="Шаг оптимизатора",ylabel="MSE на фиксированных тройках",title="От запоминания к случайному зашумлению")
        axes[0].legend()
        for name,p in files[3:]:
            df=pd.read_csv(p)
            axes[1].plot(np.arange(4),[df[f"val_band_{i}"].iloc[-1] for i in range(4)],".-",label=name)
        axes[1].set(xticks=range(4),xticklabels=["0–174","175–349","350–524","525–699"],xlabel="Шаг зашумления t",
                    ylabel="MSE на валидации",title="Ошибка по уровню шума")
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(folder/"diagnostics.png",dpi=170)
        plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument("--out",default="results/dit")
    main(Path(parser.parse_args().out))
