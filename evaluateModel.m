function evaluateModel(YTrue, YPred)

% Confusion Matrix
C = confusionmat(YTrue, YPred);

% Display confusion matrix
figure;
confusionchart(YTrue, YPred);
title('Confusion Matrix');

% Number of classes
numClasses = size(C,1);

% Initialize metrics
precision = zeros(numClasses,1);
recall = zeros(numClasses,1);
f1score = zeros(numClasses,1);

% Calculate metrics for each class
for i = 1:numClasses

    TP = C(i,i);
    FP = sum(C(:,i)) - TP;
    FN = sum(C(i,:)) - TP;
    TN = sum(C(:)) - TP - FP - FN;

    precision(i) = TP / (TP + FP + eps);
    recall(i)    = TP / (TP + FN + eps);
    f1score(i)   = 2 * (precision(i) * recall(i)) / ...
                   (precision(i) + recall(i) + eps);

end

% Overall Accuracy
accuracy = sum(diag(C)) / sum(C(:));

% Display Overall Accuracy
fprintf('\n==============================\n');
fprintf('Overall Accuracy : %.2f %%\n', accuracy*100);
fprintf('==============================\n\n');

% Display per-class metrics
classNames = categories(YTrue);

fprintf('Class\t\tPrecision\tRecall\t\tF1-Score\n');
fprintf('----------------------------------------------------------\n');

for i = 1:numClasses
    fprintf('%-10s\t%.4f\t\t%.4f\t\t%.4f\n', ...
        char(classNames(i)), ...
        precision(i), ...
        recall(i), ...
        f1score(i));
end

% Macro Average
macroPrecision = mean(precision);
macroRecall = mean(recall);
macroF1 = mean(f1score);

fprintf('----------------------------------------------------------\n');
fprintf('Macro Avg\t%.4f\t\t%.4f\t\t%.4f\n', ...
    macroPrecision, macroRecall, macroF1);

% Weighted Average
support = sum(C,2);
weightedPrecision = sum(precision .* support) / sum(support);
weightedRecall = sum(recall .* support) / sum(support);
weightedF1 = sum(f1score .* support) / sum(support);

fprintf('Weighted Avg\t%.4f\t\t%.4f\t\t%.4f\n', ...
    weightedPrecision, weightedRecall, weightedF1);

end