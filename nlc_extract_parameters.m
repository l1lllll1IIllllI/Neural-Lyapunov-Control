function weights = nlc_extract_parameters(netV)
%NLC_EXTRACT_PARAMETERS Extract concrete double weights used by dReal.
arguments
    netV (1,1) dlnetwork
end
L = netV.Learnables;
weights.W1 = getValue(L, 'fc1', 'Weights');
weights.b1 = getValue(L, 'fc1', 'Bias');
weights.W2 = getValue(L, 'fc2', 'Weights');
weights.b2 = getValue(L, 'fc2', 'Bias');
if ~isequal(size(weights.W1), [6 2]) || ~isequal(size(weights.b1), [6 1]) || ...
        ~isequal(size(weights.W2), [1 6]) || ~isequal(size(weights.b2), [1 1])
    error('NLC:WrongArchitecture', ...
        'Expected a 2-6-1 network; got W1 %s and W2 %s.', ...
        mat2str(size(weights.W1)), mat2str(size(weights.W2)));
end
weights.VRawAtOrigin = tanh(weights.W2*tanh(weights.b1) + weights.b2);
end

function value = getValue(L, layer, parameter)
idx = strcmp(string(L.Layer), layer) & strcmp(string(L.Parameter), parameter);
if nnz(idx) ~= 1
    error('NLC:MissingLearnable', 'Expected exactly one %s/%s learnable.', layer, parameter);
end
value = double(gather(extractdata(L.Value{idx})));
end
