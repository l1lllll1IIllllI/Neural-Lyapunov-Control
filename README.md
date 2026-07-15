# Neural Lyapunov Control for an Inverted Pendulum, MATLAB Version

This repository contains a first reproducible MATLAB-only implementation inspired by the NeurIPS 2019 paper **"Neural Lyapunov Control"** for the nonlinear inverted pendulum example.

The implementation uses MATLAB Deep Learning Toolbox primitives:

- `dlnetwork`
- `dlarray`
- `dlfeval`
- `dlgradient`
- custom Adam training loop

No Python code is used.

## Files

- `main_train_pendulum.m`: main training script
- `createLyapunovNet.m`: tanh MLP `NN_theta(x)`
- `modelLoss.m`: Lyapunov risk loss and gradients
- `pendulumDynamics.m`: nonlinear inverted pendulum dynamics
- `samplingFalsifier.m`: sampling-based counterexample search
- `simulateClosedLoop.m`: closed-loop ODE simulation
- `plotResults.m`: loss, `V`, `Vdot`, and trajectory plots

## System

The state is

```text
x = [theta; theta_dot] = [theta; omega]
```

The controller is a trainable linear feedback law:

```text
u = K*x
```

The nonlinear inverted pendulum dynamics are:

```text
theta_dot = omega
omega_dot = (g/l)*sin(theta) + u/(m*l^2)
```

with:

```text
g = 9.81
m = 1.0
l = 1.0
```

## Neural Lyapunov Candidate

The neural network is a tanh MLP:

- input dimension: 2
- hidden layers: 32, 32
- output dimension: 1

The Lyapunov candidate is:

```text
V(x) = NN(x) - NN(0) + c*||x||^2
```

with:

```text
c = 0.01
```

This construction makes `V(0) = 0` up to numerical precision.

## Lyapunov Risk

For sampled states `x_i`, the code computes:

```text
Vdot = gradV(x)' * f(x, u)
loss = mean(relu(-V(x))) + mean(relu(Vdot)) + V(0)^2
```

The script also includes a small controller regularization term:

```text
1e-4 * mean(u.^2)
```

## Training

Run from MATLAB:

```matlab
main_train_pendulum
```

Defaults:

- iterations: 3000
- batch size: 512
- sampling domain:
  - `theta in [-2, 2]`
  - `omega in [-3, 3]`
- initial controller:
  - `K = [-20, -8]`

Every 200 iterations, `samplingFalsifier` checks random and grid samples. Violating samples are added to a counterexample buffer and replayed in later batches.

## Falsifier

This implementation uses sampling-based verification only. It is **not** formal dReal certification.

A sample is considered a violation when:

```text
||x||^2 > eps_ball
and
(V(x) <= 0 or Vdot(x) >= 0)
```

with:

```text
eps_ball = 1e-4
```

The natural next step is to connect `dReal` as the falsifier, replacing or augmenting the sampling-based `samplingFalsifier.m`.

## Plots

After training, the script generates:

1. training loss curve
2. surface plot of `V(theta, omega)`
3. contour plot of `Vdot(theta, omega)`
4. closed-loop trajectories from several initial conditions

## Notes

All batched states are represented as 2-by-B arrays, where columns are samples. Deep learning arrays use the format `'CB'`.
