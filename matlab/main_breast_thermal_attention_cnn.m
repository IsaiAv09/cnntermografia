clear; clc; close all;

%% ==========================
% CONFIGURACION GENERAL
% ===========================
rootFolder = 'C:\Users\rvcho\Downloads\XXX\xxx2\DMR Estrasburgo';   % <-- CAMBIA ESTA RUTA
inputSize  = [640 480 1];                     % tamaño de entrada de la red
rng(1);                                       % reproducibilidad

% Proporciones por paciente
trainRatio = 0.70;
valRatio   = 0.15;
testRatio  = 0.15;

%% ==========================
% 1. LEER ARCHIVOS Y ETIQUETAS
% ===========================
[filePaths, labels, patientIDs] = collectDataset(rootFolder);

fprintf('Total de termogramas (.txt): %d\n', numel(filePaths));
disp(countcats(labels));

%% ==========================
% 2. SPLIT POR PACIENTE
% ===========================
[trainIdx, valIdx, testIdx] = splitByPatient(labels, patientIDs, trainRatio, valRatio, testRatio);

trainFiles   = filePaths(trainIdx);
trainLabels  = labels(trainIdx);
trainPatients= patientIDs(trainIdx);

valFiles     = filePaths(valIdx);
valLabels    = labels(valIdx);
valPatients  = patientIDs(valIdx);

testFiles    = filePaths(testIdx);
testLabels   = labels(testIdx);
testPatients = patientIDs(testIdx);

fprintf('\n=== Distribucion por imagen ===\n');
fprintf('Train: %d\n', numel(trainFiles));
fprintf('Val  : %d\n', numel(valFiles));
fprintf('Test : %d\n', numel(testFiles));

%% ==========================
% 3. CARGAR DATOS A MEMORIA
% ===========================
disp('Cargando conjunto de entrenamiento...');
XTrain = loadTxtTensor(trainFiles, inputSize);

disp('Cargando conjunto de validacion...');
XVal = loadTxtTensor(valFiles, inputSize);

disp('Cargando conjunto de prueba...');
XTest = loadTxtTensor(testFiles, inputSize);

YTrain = trainLabels;
YVal   = valLabels;
YTest  = testLabels;

%% ==========================
% 4. DEFINIR CNN CON ATENCION
% ===========================
classNames = categories(labels);
numClasses = numel(classNames);

lgraph = createAttentionCNN(inputSize, numClasses);

figure;
plot(lgraph);
title('Arquitectura CNN con mecanismo de atencion');

%% ==========================
% 5. ENTRENAMIENTO
% ===========================
miniBatchSize = 32;
maxEpochs     = 25;
initialLR     = 1e-3;

options = trainingOptions('adam', ...
    'InitialLearnRate', initialLR, ...
    'MaxEpochs', maxEpochs, ...
    'MiniBatchSize', miniBatchSize, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', {XVal, YVal}, ...
    'ValidationFrequency', 30, ...
    'Verbose', true, ...
    'Plots', 'training-progress', ...
    'ExecutionEnvironment', 'auto');

net = trainNetwork(XTrain, YTrain, lgraph, options);

%% ==========================
% 6. EVALUACION POR IMAGEN
% ===========================
YPred = classify(net, XTest);
accImage = mean(YPred == YTest) * 100;

fprintf('\n========================================\n');
fprintf('Exactitud de clasificacion CORRECTA por imagen: %.2f %%\n', accImage);
fprintf('========================================\n');

figure;
confusionchart(YTest, YPred);
title(sprintf('Matriz de confusion por imagen (Acc = %.2f%%)', accImage));

%% ==========================
% 7. METRICAS ADICIONALES
% ===========================
[C, order] = confusionmat(YTest, YPred);
disp('Matriz de confusion numerica (por imagen):');
disp(array2table(C, 'VariableNames', cellstr(order), 'RowNames', cellstr(order)));

% Sensibilidad / Especificidad binaria asumiendo clases: Healthy, Sick
if numel(order) == 2 && all(ismember({'Healthy','Sick'}, cellstr(order)))
    idxHealthy = find(order == 'Healthy');
    idxSick    = find(order == 'Sick');

    TN = C(idxHealthy, idxHealthy);
    FP = C(idxHealthy, idxSick);
    FN = C(idxSick, idxHealthy);
    TP = C(idxSick, idxSick);

    sensitivity = TP / max(TP + FN, 1);
    specificity = TN / max(TN + FP, 1);
    precision   = TP / max(TP + FP, 1);
    f1          = 2 * (precision * sensitivity) / max(precision + sensitivity, eps);

    fprintf('Sensibilidad (Sick): %.4f\n', sensitivity);
    fprintf('Especificidad (Healthy): %.4f\n', specificity);
    fprintf('Precision (Sick): %.4f\n', precision);
    fprintf('F1-score (Sick): %.4f\n', f1);
end

%% ==========================
% 8. EVALUACION POR PACIENTE
%    votacion mayoritaria sobre los 20 txt
% ===========================
[patientTrue, patientPred, patientList] = patientLevelVoting(testPatients, YTest, YPred);
accPatient = mean(patientTrue == patientPred) * 100;

fprintf('\n========================================\n');
fprintf('Exactitud de clasificacion CORRECTA por paciente: %.2f %%\n', accPatient);
fprintf('========================================\n');

figure;
confusionchart(patientTrue, patientPred);
title(sprintf('Matriz de confusion por paciente (Acc = %.2f%%)', accPatient));

%% ==========================
% 9. MOSTRAR ALGUNAS PREDICCIONES
% ===========================
nShow = min(9, size(XTest,4));
idxShow = randperm(size(XTest,4), nShow);

figure;
for i = 1:nShow
    subplot(3,3,i);
    imagesc(XTest(:,:,1,idxShow(i))); axis image off;
    colormap hot; colorbar;
    title(sprintf('Real: %s | Pred: %s', string(YTest(idxShow(i))), string(YPred(idxShow(i)))));
end
sgtitle('Ejemplos de clasificacion');

%% ==========================
% 10. GUARDAR MODELO
% ===========================
save('modelo_attention_cnn_termografia_2.mat', 'net', 'inputSize', 'classNames');

disp('Proceso finalizado.');