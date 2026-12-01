"""Reconstruct equivalent 2theta at 1.886 Å, progressively discarding ray information."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
WAVELENGTH = 1.886
BINS = np.arange(0, 164.5, 0.2)
CENTERS = (BINS[1:] + BINS[:-1]) / 2
WINDOWS = {'M1': (17, 26), 'M3': (52.5, 61)}


def equivalent(two_theta, wavelength):
    # First recover d with each ray's wavelength, then use the HRPT wavelength.
    arg = WAVELENGTH * np.sin(two_theta / 2) / wavelength
    return np.rad2deg(2 * np.arcsin(np.clip(arg, 0, 1)))


def peak_position(counts, group):
    lo, hi = WINDOWS[group]
    inside = (CENTERS >= lo) & (CENTERS <= hi)
    x, y = CENTERS[inside], counts[inside]
    left = x <= lo + (hi-lo)*.13
    right = x >= hi - (hi-lo)*.13
    line = np.polyfit([x[left].mean(), x[right].mean()], [y[left].mean(), y[right].mean()], 1)
    smoothed = gaussian_filter1d(y - np.polyval(line, x), 2)
    k = np.argmax(smoothed)
    a, b, c = smoothed[k-1:k+2]
    return x[k] + .1 * (a-c)/(a-2*b+c)


def weighted_quantile(values, weights, quantile=.5):
    order = values.argsort()
    cumulative = weights[order].cumsum()
    return values[order[np.searchsorted(cumulative, cumulative[-1]*quantile)]]


def detector_angles(i, j, centers):
    if centers:
        phi = -170 + 340*(i+.5)/512
        wave = .1 + 9.9*(j+.5)/512
    else:
        phi = -170 + 340*i/511
        wave = .1 + 9.9*j/511
    return equivalent(abs(np.deg2rad(phi)), wave)


def main():
    directory = Path(sys.argv[1])
    stages, checks, properties = [], [], []
    profiles = {key: np.zeros(len(CENTERS)) for key in [(g, s) for g in WINDOWS for s in ("outgoing_azimuth","hit_longitude")]}
    with np.load(HERE.parent / 'four-runs.npz') as maps:
        j, i = np.indices((512, 512))
        for seed, image in enumerate(maps.values(), start=9201):
            for centers, stage in [(False, 'published'), (True, 'pixel_centers')]:
                for group in WINDOWS:
                    angles = detector_angles(i, j, centers)
                    hist = np.histogram(angles, BINS, weights=image)[0]
                    stages.append((seed, group, 'all', stage, peak_position(hist, group), np.nan))
    for seed in range(9201, 9205):
        rays = np.fromfile(directory / str(seed) / 'rays.bin').reshape(-1, 17)
        for group, mask in [('M1', rays[:, 1] > 5), ('M3', rays[:, 1] < 2.04)]:
            selected = rays[mask]
            w, d, i, j = selected[:, :4].T
            hit, vel, inc, origin = [selected[:, s:s+3] for s in (4, 7, 10, 13)]
            speed = np.linalg.norm(vel, axis=1)
            wave = selected[:, 16] / speed
            u = vel/speed[:,None]
            v = inc/np.linalg.norm(inc, axis=1)[:,None]
            scatter = np.arctan2(np.linalg.norm(np.cross(u, v),axis=1), (u*v).sum(axis=1))
            theoretical = np.rad2deg(2*np.arcsin(WAVELENGTH/(2*d)))
            angles = equivalent(scatter, wave)
            error = np.max(abs(angles-theoretical))
            assert error < 1e-6
            assert np.all(np.abs(np.arctan2(hit[:,0],hit[:,2])*180/np.pi - (-170+(i+.5)*340/512)) <= 170/512+1e-8)
            checks.append((seed, group, len(w), error))
            polar = np.arctan2(np.hypot(u[:,0],u[:,1]),u[:,2])
            azimuth = np.arctan2(u[:,0],u[:,2])
            hit_azimuth = np.arctan2(hit[:,0],hit[:,2])
            # Longitude on the cylinder for an origin displaced only in z, or only in x.
            # The perpendicular offset of the ray from the centre gives sin(phi_hit-phi_ray).
            depth_only = azimuth + np.arcsin(-origin[:,2]*np.sin(azimuth)/.5)
            lateral_only = azimuth + np.arcsin(origin[:,0]*np.cos(azimuth)/.5)
            from_origin = azimuth + np.arcsin((origin[:,0]*np.cos(azimuth) - origin[:,2]*np.sin(azimuth))/.5)
            assert np.max(np.abs(np.arctan2(np.sin(from_origin-hit_azimuth),np.cos(from_origin-hit_azimuth)))) < 1e-7
            estimators = {
                'true_scattering': angles,
                'beam_axis_3D': equivalent(polar,wave),
                'outgoing_azimuth': equivalent(abs(azimuth),wave),
                'depth_only': equivalent(abs(depth_only),wave),
                'lateral_only': equivalent(abs(lateral_only),wave),
                'hit_longitude': equivalent(abs(hit_azimuth),wave),
                'pixel_centers': detector_angles(i,j,True),
                'published': detector_angles(i,j,False)
            }
            for stage, values in estimators.items():
                hist = np.histogram(values,BINS,weights=w)[0]
                stages.append((seed, group, 'tagged', stage, peak_position(hist,group),weighted_quantile(values,w)))
                if (group, stage) in profiles:
                    profiles[group, stage] += hist
            for name, vals in [('scattering_z_mm',1000*origin[:,2]),('scattering_x_mm',1000*origin[:,0]),
                               ('incident_horiz_deg',np.rad2deg(np.arctan2(v[:,0],v[:,2]))),('lambda_A',wave)]:
                properties.append((seed,group,name,*[weighted_quantile(vals,w,q) for q in (.16,.5,.84)]))
    df = pd.DataFrame(stages,columns=['seed','line','events','stage','peak_2theta_deg','median_2theta_deg'])
    df.to_csv(HERE / 'angles-by-seed.csv',index=False)
    pd.DataFrame(checks,columns=['seed','line','accepted_rays','max_abs_bragg_error_deg']).to_csv(HERE / 'bragg-check.csv',index=False)
    pd.DataFrame(properties,columns=['seed','line','property','p16','median','p84']).to_csv(HERE/'ray-properties.csv',index=False)
    observations = pd.read_csv(HERE.parent/'HRPT-2K.csv').to_numpy()
    fig, axes = plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
    for ax, (group, window) in zip(axes, WINDOWS.items()):
        low, high = window
        observed = observations[(observations[:,0] >= low) & (observations[:,0] <= high)]
        obs_x, obs_y = observed.T
        obs_y = obs_y - np.interp(obs_x,[obs_x[0],obs_x[-1]],[obs_y[:4].mean(),obs_y[-4:].mean()])
        ax.plot(obs_x,obs_y/obs_y.max(),color='#222222',label='HRPT, 2 K')
        for stage,label,color in [('outgoing_azimuth','Направление вылета','#017f70'),('hit_longitude','Место попадания','#c64d23')]:
            y = gaussian_filter1d(profiles[group,stage], 2)
            ax.plot(CENTERS,y/y.max(),label=label,color=color,lw=2)
        ax.set(xlim=(low+1,high-1),ylim=(-.035,1.08),xlabel='Эквивалентный 2θ при λ = 1,886 Å, °',
               title='(½ ½ ½)' if group=='M1' else '(³⁄₂ ³⁄₂ ½)')
    axes[0].set_ylabel('Интенсивность / максимум кривой')
    axes[1].legend(frameon=False,fontsize=9)
    fig.savefig(HERE/'ray-angle-comparison.png',dpi=155)
    plt.close(fig)
    print(df.groupby(['line','events','stage'],sort=False)[['peak_2theta_deg','median_2theta_deg']].mean().round(4).to_string())


if __name__ == '__main__':
    main()
