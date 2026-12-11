"""Demo of the acoustic Born operator, RTM, and damped least-squares RTM."""
import argparse
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import LinearOperator, lsqr
from matplotlib import pyplot as plt
from acoustic import Survey


def run(iterations, output):
    survey = Survey()
    z, x = np.indices(survey.shape)
    speed = np.full(survey.shape, 2050.)
    scale = survey.dt**2 * speed**2
    kernels = [survey.forward(speed,source=shot,save=True)[1] for shot in survey.shots]
    illumination = sum(np.sum((kernel*scale)**2,axis=0) for kernel in kernels)
    mask = (z >= 11) & (z < 42) & (x >= 8) & (x < 64)
    truth = (.11*np.exp(-.5*((z-21-.09*(x-36))/.7)**2)
             -.08*np.exp(-.5*((z-32-.003*(x-36)**2)/.8)**2))*mask
    trace_shape = (len(kernels),survey.nt,len(survey.receivers[1]))

    def modeling(vector):
        perturbation = np.zeros(survey.shape)
        perturbation[mask] = vector
        return np.stack([survey.forward(speed, forcing=kernel*(scale*perturbation))[0]
                         for kernel in kernels]).ravel()

    def migration(vector):
        shots = vector.reshape(trace_shape)
        return sum(survey.transpose(speed,shot,kernel,scale)
                   for shot,kernel in zip(shots,kernels))[mask]

    data = modeling(truth[mask])
    operator = LinearOperator((data.size,np.count_nonzero(mask)),
                              matvec=modeling,rmatvec=migration,dtype=float)
    rng = np.random.default_rng(7)
    a = rng.normal(size=operator.shape[1])
    b = rng.normal(size=operator.shape[0])
    lhs, rhs = np.dot(operator@a,b), np.dot(a,operator.rmatvec(b))
    if not np.isclose(lhs,rhs,rtol=1e-8,atol=1e-10):
        raise RuntimeError("Born operator and migration failed the dot-product check")
    direct = migration(data)
    rtm = np.zeros(survey.shape)
    rtm[mask] = direct / (illumination[mask]+.03*illumination[mask].max())
    result = lsqr(operator,data,damp=.02,iter_lim=iterations,atol=1e-10,btol=1e-10)
    lsrtm = np.zeros(survey.shape)
    lsrtm[mask] = result[0]
    print(f"Iterations {result[2]} | relative residual {result[3]/np.linalg.norm(data):.4f}")
    print(f"Relative model error {np.linalg.norm(lsrtm-truth)/np.linalg.norm(truth):.4f}")
    fig, axes = plt.subplots(2,2,figsize=(10,7),layout="constrained")
    limit = np.max(np.abs(truth))
    for ax, image, label in zip(axes.ravel(),[truth,rtm,lsrtm,illumination],
                                ["True squared-velocity contrast","Illumination-scaled RTM","Damped LSRTM","Source illumination"]):
        colors = {"cmap":"magma"} if label.endswith("illumination") else {"cmap":"RdBu_r","vmin":-limit,"vmax":limit}
        fig.colorbar(ax.imshow(image, **colors),ax=ax)
        ax.set(title=label,xlabel="Lateral sample",ylabel="Depth sample")
    fig.savefig(output,dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations",type=int,default=18,choices=range(1,101),metavar="1–100")
    parser.add_argument("--output",type=Path,default=Path("imaging.png"))
    settings = parser.parse_args()
    run(settings.iterations,settings.output)
