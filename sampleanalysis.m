%% Behavioral information preservation

conditions = [
    "time"
    "offer delay"
    "wait zone countdown"
    "value"
    "value in wait zone"
    "offer delay in wait zone"
    "track"
    "offer zone"
    "wait zone"
    "decision"
    ];

results = struct();

for i = 1:length(conditions)

    condition = conditions(i);
    field = matlab.lang.makeValidName(condition);

    fprintf('\nAnalyzing %s (%d/%d)\n', ...
        condition, i, length(conditions));

    rng(1200);

    [p, result] = umapAnalysis(manifoldLOshallow, condition);

    results.(field) = result;
    results.(field).p = p;
    results.(field).condition = condition;

end

%%  behavioral metrics

Zscores = cell(length(conditions), 1);
pValues = cell(length(conditions), 1);

for i = 1:length(conditions)

    field = matlab.lang.makeValidName(conditions(i));

    Zscores{i} = results.(field).realZ;
    pValues{i} = results.(field).p;

end

behavioralResults = table(conditions, Zscores, pValues);

%% Save results

save('LO_shallow_Analysis.mat', ...
    'results', ...
    'behavioralResults', ...
    'conditions');