clear; clc;

imds = imageDatastore('D:\std dataset script identification\CVSI\CVSI\BI', ...
    'IncludeSubfolders',true, ...
    'LabelSource','foldernames');

[trainDS,valDS] = splitEachLabel(imds,0.8,'randomized');

inputSize=[128 128 3];

augTrain=augmentedImageDatastore(inputSize,trainDS);
augVal=augmentedImageDatastore(inputSize,valDS);

layers=createCNN(inputSize,numel(categories(imds.Labels)));

options=trainingOptions('adam', ...
    'MaxEpochs',10,...
    'MiniBatchSize',32,...
    'Shuffle','every-epoch',...
    'ValidationData',augVal,...
    'Plots','training-progress',...
    'Verbose',false);

net=trainNetwork(augTrain,layers,options);

YPred=classify(net,augVal);
YTrue=valDS.Labels;

evaluateModel(YTrue,YPred);
