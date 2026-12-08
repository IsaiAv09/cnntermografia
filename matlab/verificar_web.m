% Compara las probabilidades de MATLAB con las de la pagina web.
% Ejecutalo en MATLAB Online con los .m de este repo en la ruta.
load('modelo_attention_cnn_termografia_2.mat', 'net', 'inputSize', 'classNames');
carpeta = 'T0276.1.1.D.2015-03-13.04 HEALTHY';   % <-- cambia a la carpeta del paciente
f = dir(fullfile(carpeta, '*.txt'));
files = fullfile({f.folder}, {f.name})';
X = loadTxtTensor(files, inputSize);
[YPred, scores] = classify(net, X);
disp(table(string({f.name})', round(100*scores(:,2),1), YPred, ...
     'VariableNames', {'Imagen','P_Sick_pct','Pred'}));
fprintf('Votacion: %d Healthy / %d Sick -> %s\n', sum(YPred=='Healthy'), sum(YPred=='Sick'), string(mode(YPred)));
