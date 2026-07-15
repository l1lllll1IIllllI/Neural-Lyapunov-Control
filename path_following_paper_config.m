function c = path_following_paper_config
%PATH_FOLLOWING_PAPER_CONFIG Published NeurIPS 2019 path-following setup.
c.speed = 6;
c.wheelbase = 1;
c.curvature = 1;
c.ballLower = 0.2;
c.ballUpper = 0.8;
c.delta = 1e-2;
% The official notebook's final cell rechecks Vdot <= -1e-5.
c.lieUpperBound = -1e-5;
c.gridSize = 401;
c.simulationTime = 8;
c.initialConditions = [0.70 0.00; -0.60 0.25; 0.20 -0.65; -0.30 -0.45].';

% Appendix B, rounded to four decimal places as published.
c.W1 = [-2.5250 -0.1841; ...
        -0.4774 -0.6964; ...
        -0.5239 -0.5862; ...
        -0.0232 -0.5032; ...
        -0.0627 -0.5620; ...
         1.3562  2.5184];
c.W2 = [0.6251 -1.0490 -1.0708 0.4644 0.7019 -1.1287];
c.b1 = [-1.2776; -0.4641; -0.3699; 0.9194; 0.9758; 1.3282];
c.b2 = 0.0997;
c.K = [-0.8471 -1.6414];
c.certificate = 'V=tanh(W2*tanh(W1*[de;thetae]+b1)+b2)';
end
