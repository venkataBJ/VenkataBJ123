classdef quantumLayer < nnet.layer.Layer

    properties (Learnable)
        Theta
    end

    methods

        function layer = quantumLayer(name,numQubits)

            layer.Name = name;
            layer.Description = "Multi-Qubit Inspired Layer";

            layer.Theta = single(rand(numQubits,1));

        end

        function Z = predict(layer,X)

            theta = layer.Theta;

            expVal = -sin(theta);

            numQ = length(expVal);

            feat = size(X,1);

            block = floor(feat/numQ);

            Z = X;

            for i = 1:numQ

                idx1 = (i-1)*block + 1;

                if i==numQ
                    idx2 = feat;
                else
                    idx2 = i*block;
                end

                Z(idx1:idx2,:) = X(idx1:idx2,:) .* expVal(i);

            end

        end

        function [dLdX,dLdTheta] = backward(layer,X,~,dLdZ,~)

            theta = layer.Theta;

            expVal = -sin(theta);

            dExp = -cos(theta);

            numQ = length(theta);

            feat = size(X,1);

            block = floor(feat/numQ);

            dLdX = dLdZ;

            dLdTheta = zeros(size(theta),'single');

            for i = 1:numQ

                idx1 = (i-1)*block + 1;

                if i==numQ
                    idx2 = feat;
                else
                    idx2 = i*block;
                end

                dLdX(idx1:idx2,:) = ...
                    dLdZ(idx1:idx2,:) .* expVal(i);

                dLdTheta(i) = sum( ...
                    dLdZ(idx1:idx2,:) .* ...
                    X(idx1:idx2,:) .* ...
                    dExp(i), ...
                    'all');

            end

        end

    end

end