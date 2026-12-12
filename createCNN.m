function layers = createCNN(inputSize, numClasses)

layers = [
    imageInputLayer(inputSize)

    convolution2dLayer(3,32,'Padding','same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2,'Stride',2)

    convolution2dLayer(3,64,'Padding','same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2,'Stride',2)

    convolution2dLayer(3,128,'Padding','same')
    batchNormalizationLayer
    reluLayer
    maxPooling2dLayer(2,'Stride',2)

    fullyConnectedLayer(128)
    reluLayer
    dropoutLayer(0.5)

    % --- ACTIVE QUANTUM LAYER ---
    quantumLayer('q_layer',2)
    fullyConnectedLayer(numClasses)
    softmaxLayer
    classificationLayer
];

end