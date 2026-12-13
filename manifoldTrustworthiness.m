function T = manifoldTrustworthiness(X, Z, k)
% X – original neural activity
% Z - embedding
% k – n_neighbors

n = size(X, 1);

assert(k < n/2, 'k must be less than n/2');

idxZ = knnsearch(Z, Z, 'K', k+1);

penalty = 0;

for i = 1:n

    % Rank observations in original space
    d = pdist2(X(i,:), X);
    d(i) = Inf;
    [~, order] = sort(d);

    ranks = zeros(1, n);
    ranks(order) = 1:n;

    % Neighbors in embedded space
    neighbors = idxZ(i,:);
    neighbors(neighbors == i) = [];
    neighbors = neighbors(1:k);

    % Original ranks of embedded neighbors
    r = ranks(neighbors);

    % Penalize false neighbors
    penalty = penalty + sum(max(r-k, 0));

end

T = 1 - (2 * penalty) / ...
    (n*k*(2*n-3*k-1));

end