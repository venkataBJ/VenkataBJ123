clc;
clear;


%% Dataset Path
datasetPath = 'D:\MNIST_dataset\test';     % Change to your dataset folder

%% Create Image Datastore
imds = imageDatastore(datasetPath,...
    'IncludeSubfolders',true,...
    'LabelSource','foldernames');

%% Display Classes
disp('Classes:');
disp(categories(imds.Labels));

%% Split Dataset (80% Training, 20% Testing)
[imdsTrain, imdsTest] = splitEachLabel(imds,0.8,'randomized');

%% Image Size
inputSize = [224 224 3];

%% Resize Images Automatically
augTrain = augmentedImageDatastore(inputSize(1:2),imdsTrain);
augTest  = augmentedImageDatastore(inputSize(1:2),imdsTest);

%% Number of Classes
numClasses = numel(categories(imdsTrain.Labels));

%% CNN Architecture
layers = [

imageInputLayer(inputSize,'Name','input')

convolution2dLayer(3,32,'Padding','same','Name','conv1')
batchNormalizationLayer('Name','bn1')
reluLayer('Name','relu1')
maxPooling2dLayer(2,'Stride',2,'Name','pool1')

convolution2dLayer(3,64,'Padding','same','Name','conv2')
batchNormalizationLayer('Name','bn2')
reluLayer('Name','relu2')
maxPooling2dLayer(2,'Stride',2,'Name','pool2')

convolution2dLayer(3,128,'Padding','same','Name','conv3')
batchNormalizationLayer('Name','bn3')
reluLayer('Name','relu3')
maxPooling2dLayer(2,'Stride',2,'Name','pool3')

fullyConnectedLayer(128,'Name','fc1')
reluLayer('Name','relu4')
dropoutLayer(0.5,'Name','dropout')

fullyConnectedLayer(numClasses,'Name','fc2')

softmaxLayer('Name','softmax')
classificationLayer('Name','output')
];

%% Training Options
options = trainingOptions('adam', ...
    'InitialLearnRate',1e-4, ...
    'MaxEpochs',20, ...
    'MiniBatchSize',32, ...
    'Shuffle','every-epoch', ...
    'ValidationData',augTest, ...
    'ValidationFrequency',10, ...
    'Verbose',true, ...
    'Plots','training-progress');

%% Train Network
net = trainNetwork(augTrain,layers,options);

%% Test Network
YPred = classify(net,augTest);
YTest = imdsTest.Labels;

%% Accuracy
accuracy = sum(YPred == YTest) / numel(YTest) * 100;
fprintf('Test Accuracy = %.2f%%\n', accuracy);

%% Confusion Matrix
figure;
confusionchart(YTest,YPred);
title('Confusion Matrix');

%% Save Trained Network
%save('CNN_Model.mat','net');
%disp('CNN model saved successfully.');