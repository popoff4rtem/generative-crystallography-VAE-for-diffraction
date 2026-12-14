"""Peak matching with deterministic post-hoc reduction in detector order."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from compare import apices
from evaluate import native_quality


def evaluate_frames(truth,output,d,bins):
    quality=native_quality(output,truth).cpu().numpy()
    px=bins.cpu().numpy().ravel()
    weight=np.bincount(px,minlength=len(d)+1)[1:].clip(1)
    def peaks(image):
        # Fixed summation order and float64 avoid random changes in the apex of flat peaks.
        sums=np.bincount(px,weights=image.ravel(),minlength=len(d)+1)[1:]
        return apices(sums/weight,d)
    rows=[]
    for (mse,ssim),ref,pred in zip(quality,truth.cpu().numpy(),output.cpu().numpy()):
        x,y=peaks(ref),peaks(pred)
        delta=abs(x[:,None]-y[None,:])
        a,b=linear_sum_assignment(np.where(delta<=.025,delta,1.e4))
        ok=delta[a,b]<=.025
        rows.append([float(mse),float(ssim),len(x),len(y),int(ok.sum()),float(delta[a[ok],b[ok]].sum())])
    return np.asarray(rows)
