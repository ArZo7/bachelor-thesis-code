load gen.mat; INJ = load('inj.mat');
data = data - repmat(mean(data,2),[1 size(data,2)]);
[obsVars rows] = size(data); half = round(rows/4);
IFModelSet = learnIFModelSet_inj(INJ, data(:,1:half), 1, 2, 0.01, 5000, 5, 0);
best = chooseBestIFModel(IFModelSet, data(:,half+1:rows), 1, 0);
[ASet, meanSet] = bootstrap_inj(INJ, best, data, 5000, 10, 0);
[models, probability] = inferenceModel(ASet, meanSet, 4.3);
nh = best.numberOfLatent; nmodels = length(models);
A1 = ASet{1}; A10 = ASet{10};
if nmodels > 0, B1 = models{1}.B; e1 = models{1}.e; else B1 = []; e1 = []; end
save('-v7','full_oct.mat','nh','nmodels','probability','A1','A10','B1','e1');
