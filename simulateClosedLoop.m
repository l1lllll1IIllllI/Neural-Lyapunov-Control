function sim = simulateClosedLoop(K, x0, params, tspan)
%SIMULATECLOSEDLOOP Simulate nonlinear pendulum with trainable linear K.
%
% Inputs:
%   K:      dlarray or numeric 1-by-2 controller gain.
%   x0:     numeric 2-by-1 initial condition.
%   params: pendulum parameters.
%   tspan:  numeric time vector or [t0 tf].

if isa(K, 'dlarray')
    Knum = double(gather(extractdata(K)));
else
    Knum = double(K);
end
Knum = reshape(Knum, 1, 2);
x0 = double(x0(:));

odefun = @(t, x) closedLoopRhs(t, x, Knum, params);
opts = odeset('RelTol', 1e-8, 'AbsTol', 1e-10);
[t, x] = ode45(odefun, tspan, x0, opts);

sim.t = t;
sim.x = x;
sim.u = (Knum * x')';
end

function dx = closedLoopRhs(~, x, K, params)
u = K * x(:);
dx = [
    x(2);
    (params.g / params.l) * sin(x(1)) + u / (params.m * params.l^2)
    ];
end
