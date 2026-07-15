function net = createLyapunovNet()
%CREATELYAPUNOVNET Create tanh MLP NN_theta(x): R^2 -> R.
%
% The Lyapunov candidate itself is formed outside the network as
%   V(x) = NN(x) - NN(0) + c*||x||^2.
%
% Input dlarray format expected by predict: 'CB', where each column is one
% state sample [theta; omega].

layers = [
    featureInputLayer(2, 'Normalization', 'none', 'Name', 'state')
    fullyConnectedLayer(32, 'Name', 'fc1')
    tanhLayer('Name', 'tanh1')
    fullyConnectedLayer(32, 'Name', 'fc2')
    tanhLayer('Name', 'tanh2')
    fullyConnectedLayer(1, 'Name', 'value')];

net = dlnetwork(layers);
end
