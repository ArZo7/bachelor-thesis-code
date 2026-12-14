% data from the original generator: test (a) of tests.m (3 observed, 1 latent), T = 4000
rand('seed', 9*171); randn('seed', 9*171);
structure = [0 0 0 0;1 0 0 1;0 0 0 1;0 0 0 0];
model = createValidModel(3, 1, structure);
shapes = {'laplace','chi-square','laplace','chi-square'};
[data,m,v,w] = generateData(0.01, 4000, 2, shapes, 3, 1, model);
Btrue = model.B;
save('-v7', 'gen.mat', 'data', 'Btrue');
