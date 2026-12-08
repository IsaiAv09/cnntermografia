function lgraph = createAttentionCNN(inputSize, numClasses)

% Bloque inicial
inputLayers = [
    imageInputLayer(inputSize, 'Normalization', 'none', 'Name', 'input')

    convolution2dLayer(3,16,'Padding','same','Name','conv1')
    batchNormalizationLayer('Name','bn1')
    reluLayer('Name','relu1')
    ];

% Atención 1
att1Layers = [
    convolution2dLayer(1,16,'Padding','same','Name','att1_conv')
    sigmoidLayer('Name','att1_sig')
    ];

mult1 = multiplicationLayer(2,'Name','att1_mult');

midLayers = [
    maxPooling2dLayer(2,'Stride',2,'Name','pool1')

    convolution2dLayer(3,32,'Padding','same','Name','conv2')
    batchNormalizationLayer('Name','bn2')
    reluLayer('Name','relu2')
    ];

% Atención 2
att2Layers = [
    convolution2dLayer(1,32,'Padding','same','Name','att2_conv')
    sigmoidLayer('Name','att2_sig')
    ];

mult2 = multiplicationLayer(2,'Name','att2_mult');

tailLayers = [
    maxPooling2dLayer(2,'Stride',2,'Name','pool2')

    convolution2dLayer(3,64,'Padding','same','Name','conv3')
    batchNormalizationLayer('Name','bn3')
    reluLayer('Name','relu3')

    globalAveragePooling2dLayer('Name','gap')
    fullyConnectedLayer(64,'Name','fc1')
    reluLayer('Name','relu_fc1')
    dropoutLayer(0.3,'Name','drop1')
    fullyConnectedLayer(numClasses,'Name','fc_out')
    softmaxLayer('Name','softmax')
    classificationLayer('Name','classoutput')
    ];

% Crear grafo
lgraph = layerGraph();

% Agregar capas
lgraph = addLayers(lgraph, inputLayers);
lgraph = addLayers(lgraph, att1Layers);
lgraph = addLayers(lgraph, mult1);
lgraph = addLayers(lgraph, midLayers);
lgraph = addLayers(lgraph, att2Layers);
lgraph = addLayers(lgraph, mult2);
lgraph = addLayers(lgraph, tailLayers);

% Conexiones atención 1
lgraph = connectLayers(lgraph, 'relu1', 'att1_conv');
lgraph = connectLayers(lgraph, 'relu1', 'att1_mult/in1');
lgraph = connectLayers(lgraph, 'att1_sig', 'att1_mult/in2');
lgraph = connectLayers(lgraph, 'att1_mult', 'pool1');

% Conexiones atención 2
lgraph = connectLayers(lgraph, 'relu2', 'att2_conv');
lgraph = connectLayers(lgraph, 'relu2', 'att2_mult/in1');
lgraph = connectLayers(lgraph, 'att2_sig', 'att2_mult/in2');
lgraph = connectLayers(lgraph, 'att2_mult', 'pool2');

end


% function lgraph = createAttentionCNN(inputSize, numClasses)
% 
% layersMain = [
%     imageInputLayer(inputSize, 'Normalization', 'none', 'Name', 'input')
% 
%     convolution2dLayer(3,16,'Padding','same','Name','conv1')
%     batchNormalizationLayer('Name','bn1')
%     reluLayer('Name','relu1')
%     ];
% 
% att1 = [
%     convolution2dLayer(1,16,'Padding','same','Name','att1_conv')
%     sigmoidLayer('Name','att1_sig')
%     ];
% 
% afterAtt1 = [
%     multiplicationLayer(2,'Name','att1_mult')
%     maxPooling2dLayer(2,'Stride',2,'Name','pool1')
% 
%     convolution2dLayer(3,32,'Padding','same','Name','conv2')
%     batchNormalizationLayer('Name','bn2')
%     reluLayer('Name','relu2')
%     ];
% 
% att2 = [
%     convolution2dLayer(1,32,'Padding','same','Name','att2_conv')
%     sigmoidLayer('Name','att2_sig')
%     ];
% 
% tail = [
%     multiplicationLayer(2,'Name','att2_mult')
%     maxPooling2dLayer(2,'Stride',2,'Name','pool2')
% 
%     convolution2dLayer(3,64,'Padding','same','Name','conv3')
%     batchNormalizationLayer('Name','bn3')
%     reluLayer('Name','relu3')
% 
%     globalAveragePooling2dLayer('Name','gap')
%     fullyConnectedLayer(64,'Name','fc1')
%     reluLayer('Name','relu_fc1')
%     dropoutLayer(0.3,'Name','drop1')
%     fullyConnectedLayer(numClasses,'Name','fc_out')
%     softmaxLayer('Name','softmax')
%     classificationLayer('Name','classoutput')
%     ];
% 
% lgraph = layerGraph;
% lgraph = addLayers(lgraph, layersMain);
% lgraph = addLayers(lgraph, att1);
% lgraph = addLayers(lgraph, afterAtt1);
% lgraph = addLayers(lgraph, att2);
% lgraph = addLayers(lgraph, tail);
% 
% % Conexiones bloque 1
% lgraph = connectLayers(lgraph,'relu1','att1_conv');
% lgraph = connectLayers(lgraph,'relu1','att1_mult/in1');
% lgraph = connectLayers(lgraph,'att1_sig','att1_mult/in2');
% 
% % Conexiones bloque 2
% lgraph = connectLayers(lgraph,'relu2','att2_conv');
% lgraph = connectLayers(lgraph,'relu2','att2_mult/in1');
% lgraph = connectLayers(lgraph,'att2_sig','att2_mult/in2');
% 
% % Conexiones secuenciales
% lgraph = connectLayers(lgraph,'relu1','att1_conv');
% lgraph = connectLayers(lgraph,'att1_mult','pool1');
% lgraph = connectLayers(lgraph,'relu2','att2_conv');
% lgraph = connectLayers(lgraph,'att2_mult','pool2');
% 
% end