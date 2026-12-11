# Seismic RTM and LSRTM Lab

A reproducible 2D acoustic comparison of adjoint migration and damped least-squares migration. A synthetic two-reflector model provides the known linearized squared-velocity contrast.

## Run the experiment

```sh
python -m pip install -r requirements.txt
python imaging.py --iterations 18 --output imaging.png
```

The script checks the Born operator and migration with a dot-product identity and prints the final relative data residual and model error. The figure shows the true contrast, illumination-scaled RTM, LSRTM, and summed source illumination.

The time-domain Born operator injects a contrast-weighted background Laplacian at each time step. Its discrete transpose applies the same sampling and sponge as the forward operator. LSQR minimizes the residual with identity damping in a fixed imaging window. This first experiment assumes a known constant background, acoustic single scattering, and noiseless traces.

See [LICENSE](LICENSE) for usage terms.
