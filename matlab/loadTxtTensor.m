function X = loadTxtTensor(fileList, inputSize)
% Devuelve X con tamaño [H W 1 N]

H = inputSize(1);
W = inputSize(2);
N = numel(fileList);

X = zeros(H, W, 1, N, 'single');

for i = 1:N
    A = readTemperatureTxt(fileList{i});

    % Redimensionar
    A = imresize(A, [H W], 'bilinear');

    % Normalizacion robusta por imagen
    A = single(A);
    mn = min(A(:));
    mx = max(A(:));
    if mx > mn
        A = (A - mn) / (mx - mn);
    else
        A = zeros(size(A), 'single');
    end

    X(:,:,1,i) = A;
end

end