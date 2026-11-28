"""Validate geometry in original latent coordinates; t-SNE is only a visualization."""
import argparse,itertools,json
import numpy as np
from scipy.stats import spearmanr, rankdata, kstest, chi2
from scipy.spatial.distance import pdist,squareform,cdist
from scipy.sparse.csgraph import connected_components
from sklearn.neighbors import kneighbors_graph
from sklearn.metrics import silhouette_score
from sklearn.manifold import TSNE
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fit import CACHE, OUT
from normal_latent import GaussianCoordinates

def mantel(physical,centers,rng):
    p=squareform(pdist(physical));u=np.triu_indices(len(p),1);z=rankdata(pdist(centers));z=(z-z.mean())/z.std()
    def corr(ids):
        r=rankdata(p[np.ix_(ids,ids)][u]);return float(np.mean(z*(r-r.mean())/r.std()))
    obs=corr(np.arange(len(p)))
    perms=list(itertools.permutations(range(len(p)))) if len(p)<=5 else [rng.permutation(len(p)) for _ in range(4999)]
    exact=len(p)<=5; pv=(sum(corr(list(q))>=obs-1e-10 for q in perms)+(0 if exact else 1))/(len(perms)+(0 if exact else 1))
    return dict(rho=obs,p=pv,permutations=len(perms))
def main():
    rng=np.random.default_rng(337);d=np.load(OUT/'latent.npz');f=GaussianCoordinates(OUT/'coordinate-transform.npz')
    split='novel' if (d['split']=='novel').any() else 'test'
    ix=d['split']==split;mu=d['mu'][ix];sd=np.exp(.5*d['logvar'][ix]);labels=d['labels'][ix];classes=np.unique(labels)
    # Posterior centroids in a nonlinear chart require E[T(z)|x], not T(E[z|x]).
    expected=np.mean([f.transform(mu+sd*rng.normal(size=mu.shape)) for _ in range(256)],axis=0)
    z=f.transform(np.tile(mu,(32,1))+np.tile(sd,(32,1))*rng.normal(size=(32*len(mu),mu.shape[1])))
    cent=np.stack([expected[labels==i].mean(0) for i in classes]);feature=d['properties'][classes]
    result={'n':len(mu),'n_materials':len(classes),'centroid_geometry':mantel(feature,cent,rng),'silhouette_means':float(silhouette_score(expected,labels)),
            'silhouette_single_draw':float(silhouette_score(z[:len(mu)],labels)), 'posterior_max_abs_mean':float(np.max(abs(z.mean(0)))),
            'posterior_std_range':[float(z.std(0).min()),float(z.std(0).max())],'normal_projection_ks_median':float(np.median([kstest(z@v,'norm').statistic for v in (lambda a:a/np.linalg.norm(a,axis=1)[:,None])(rng.normal(size=(64,16)))])),
            'chi2_radius_ks':float(kstest(np.sum(z*z,1),chi2(16).cdf).statistic),'connections':{}}
    for name,samples in [('means',expected),('posterior',z[:len(mu)])]:
        result['connections'][name]={str(k):int(connected_components(kneighbors_graph(samples,k),directed=False)[0]) for k in [3,5,10,15]}
    names=np.load(CACHE/'basis.npz')['classes']
    fig,axs=plt.subplots(1,2,figsize=(15,6.5),layout='constrained')
    for ax,data,title in zip(axs,[expected,z[:len(mu)]],['Среднее апостериорного распределения','Одна выборка на карту']):
        emb=TSNE(n_components=2,perplexity=min(20,len(data)//3),init='pca',learning_rate='auto',random_state=406).fit_transform(data)
        for i in classes:
            subset=emb[labels==i];ax.scatter(*subset.T,s=14,c=[plt.cm.turbo(i/30)])
            if ax is axs[0]:ax.annotate(names[i],subset.mean(0),xytext=(3,3),textcoords='offset points',size=7,bbox=dict(facecolor='white',linewidth=0,alpha=.65,pad=.3))
        ax.set(title=title,xticks=[],yticks=[])
    fig.savefig(OUT/'tsne.png',dpi=160);plt.close(fig)
    (OUT/'geometry.json').write_text(json.dumps(result,indent=2))
    np.savez_compressed(OUT/'latent-checked.npz',posterior_mean=expected,posterior_sample=z[:len(mu)],labels=labels,centroids=cent,properties=feature)
    print(result,flush=True)
if __name__=='__main__':main()
