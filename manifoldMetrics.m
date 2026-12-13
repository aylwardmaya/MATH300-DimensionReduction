function [T, overlap] = manifoldMetrics(X, Z, k, nSample)

    n = size(X,1);
    maxK = max(k);

    assert(size(Z,1) == n, 'Row counts must match');
    assert(all(k > 0 & k == floor(k) & k < n/2), ...
        'Invalid neighborhood size');

    % Reproducible reference point sampling
    rng(42);
    nSample = min(nSample,n);
    idx = randperm(n,nSample);

    penalty = zeros(size(k));
    overlap = zeros(size(k));

    % Find embedded neighbors for sampled points only
    idxZ = knnsearch(Z,Z(idx,:),'K',maxK+1);

    for i = 1:nSample

        p = idx(i);

        % Distances to all original observations
        d = pdist2(X(p,:),X);
        d(p) = Inf;

        % Remove self from embedded neighbors
        nz = idxZ(i,:);
        nz(nz == p) = [];
        nz = nz(1:maxK);

        % Distances of embedded neighbors
        dn = d(nz);

        % Calculate ranks without sorting all n distances
        v = unique(dn(:));
        edges = unique([-Inf; v; v+eps(v); Inf]);

        counts = histcounts(d,edges);
        cumulative = [0,cumsum(counts)];

        [~,loc] = ismember(dn,edges);
        r = cumulative(loc)+1;

        % Resolve distance ties by observation index
        for m = find(counts(loc)>1)
            tied = find(d == dn(m));
            r(m) = r(m)+sum(tied < nz(m));
        end

        % Calculate both metrics for each k
        for j = 1:numel(k)

            kj = k(j);
            rk = r(1:kj);

            overlap(j) = overlap(j) + sum(rk <= kj)/kj;
            penalty(j) = penalty(j) + sum(max(rk-kj,0));

        end
    end

    overlap = overlap/nSample;

    T = 1 - (2*penalty) ./ ...
        (nSample.*k.*(2*n-3*k-1));

end