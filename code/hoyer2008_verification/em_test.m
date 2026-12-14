load em_in.mat
for it = [10 50 5000]
  [A,M,V,W,obj] = learnIFModelMEX(X, it, A0, M0, V0, W0, 0.01, 1);
  eval(sprintf('A%d=A; M%d=M; V%d=V; W%d=W;', it, it, it, it));
end
load gen.mat; data = data - repmat(mean(data,2),[1 size(data,2)]);
[Aboot,M,V,W,obj] = learnIFModelMEX(data, 500, A5000, M5000, V5000, W5000, 0.01, 0);
save('-v7','em_oct.mat','A10','M10','V10','W10','A50','M50','V50','W50','A5000','M5000','V5000','W5000','Aboot');
