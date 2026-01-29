clc; clear;

%% ----------------------- Paths & Datastore -----------------------
datasetPath = 'G:\charecterdataset\COMBINE';  % <-- change if needed
imds = imageDatastore(datasetPath, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');

% Stratified split
[imdsTrain, imdsRest] = splitEachLabel(imds, 0.7, 'randomized');
[imdsVal,   imdsTest] = splitEachLabel(imdsRest, 0.5, 'randomized');

%% ----------------------- Model & Input Size ----------------------
net = inceptionv3;                     % Requires Deep Learning Toolbox Model for Inception-v3
inputSize = net.Layers(1).InputSize;   % [299 299 3]
numClasses = numel(categories(imdsTrain.Labels));

%% ----------------------- Augmentation ----------------------------
augmenter = imageDataAugmenter( ...
    'RandRotation', [-10, 10], ...
    'RandXTranslation', [-10 10], ...
    'RandYTranslation', [-10 10], ...
    'RandXScale', [0.9 1.1], ...
    'RandYScale', [0.9 1.1]);

augTrain = augmentedImageDatastore(inputSize(1:2), imdsTrain, ...
    'DataAugmentation', augmenter, 'ColorPreprocessing', 'gray2rgb');
augVal   = augmentedImageDatastore(inputSize(1:2), imdsVal, ...
    'ColorPreprocessing', 'gray2rgb');
augTest  = augmentedImageDatastore(inputSize(1:2), imdsTest, ...
    'ColorPreprocessing', 'gray2rgb');

%% ----------------------- Modify Network --------------------------
lgraph = layerGraph(net);

% --- Insert extra convolutional block before final FC classifier ---
newConv = convolution2dLayer(3, 256, 'Padding','same', 'Name','new_conv3x3');
newBN   = batchNormalizationLayer('Name','new_bn');
newRelu = reluLayer('Name','new_relu');

% Add new layers
lgraph = addLayers(lgraph, [newConv; newBN; newRelu]);

% Disconnect avg_pool → predictions
lgraph = disconnectLayers(lgraph, 'avg_pool', 'predictions');

% Reconnect avg_pool → new_conv3x3 → new_bn → new_relu → predictions
lgraph = connectLayers(lgraph, 'avg_pool', 'new_conv3x3');
lgraph = connectLayers(lgraph, 'new_relu', 'predictions');

% --- Replace final classifier layers ---
newLayers = [
    fullyConnectedLayer(numClasses, 'Name','new_fc', ...
        'WeightLearnRateFactor',10, 'BiasLearnRateFactor',10)
    softmaxLayer('Name','new_softmax')
    classificationLayer('Name','new_classoutput')];

lgraph = replaceLayer(lgraph, 'predictions', newLayers(1));
lgraph = replaceLayer(lgraph, 'predictions_softmax', newLayers(2));
lgraph = replaceLayer(lgraph, 'ClassificationLayer_predictions', newLayers(3));

% Optional: visualize network to confirm modification
% analyzeNetwork(lgraph)

%% ----------------------- Training Options ------------------------
miniBatchSize = 32;
valFreq = max(1, floor(numel(imdsTrain.Files)/miniBatchSize));

opts = trainingOptions('adam', ...
    'MiniBatchSize', miniBatchSize, ...
    'InitialLearnRate', 1e-4, ...
    'MaxEpochs', 15, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', augVal, ...
    'ValidationFrequency', valFreq, ...
    'Plots', 'training-progress', ...
    'Verbose', false, ...
    'ExecutionEnvironment', 'auto');

%% ----------------------- Train ----------------------------------
tic;
netTL = trainNetwork(augTrain, lgraph, opts);
trainTime = toc;
fprintf('Training completed in %.2f seconds.\n', trainTime);

%% ----------------------- Evaluate: Accuracy ----------------------
[Ypred, scores] = classify(netTL, augTest);
Ytrue = imdsTest.Labels;

acc = mean(Ypred == Ytrue);
fprintf('Test Accuracy: %.2f%%\n', 100*acc);

%% ----------------------- Confusion Matrix ------------------------
figure;
confusionchart(Ytrue, Ypred);
title(sprintf('Inception-v3 (TL + Extra Conv) Confusion Matrix — Acc: %.2f%%', 100*acc));

%% ----------------------- ROC (per-class & macro) -----------------
classes = categories(Ytrue);
numC = numel(classes);
aucPerClass = zeros(numC,1);

figure; hold on;
for c = 1:numC
    posClass = classes{c};
    [Xroc, Yroc, ~, AUC] = perfcurve(Ytrue, scores(:,c), posClass);
    plot(Xroc, Yroc, 'DisplayName', sprintf('%s (AUC=%.3f)', posClass, AUC));
    aucPerClass(c) = AUC;
end
xlabel('False Positive Rate'); ylabel('True Positive Rate');
title('Per-class ROC — Inception-v3 (TL + Extra Conv)');
legend('Location','SouthEast'); grid on; hold off;

macroAUC = mean(aucPerClass);
fprintf('Macro-average AUC: %.4f\n', macroAUC);

%% ----------------------- (Optional) Save Model -------------------
% save('inceptionv3_classifier_with_conv.mat','netTL','classes');
