function y = predict_temperature(X)
%PREDICT_TEMPERATURE Predict average A1/A2 air temperature in degrees F.
% X must be an N-by-48 numeric matrix in the exact Regression Learner order.

    modelFile = fullfile(fileparts(mfilename('fullpath')), 'trainedModel.mat');
    S = load(modelFile, 'trainedModel');

    if ~isfield(S, 'trainedModel')
        error('trainedModel.mat must contain a variable named trainedModel.');
    end

    predictorNames = { ...
        'logRMS_ch1','logNF_ch1','logRMS_ch2','logNF_ch2', ...
        'logRMS_ch3','logNF_ch3','logRMS_ch4','logNF_ch4', ...
        'logRMS_ch5','logNF_ch5','logRMS_ch6','logNF_ch6', ...
        'logRMS_ch7','logNF_ch7','logRMS_ch8','logNF_ch8', ...
        'f1','f1_found','f1_avg2h','f1_avg6h','f1_avg24h', ...
        'f2','f2_found','f2_avg2h','f2_avg6h','f2_avg24h', ...
        'f3','f3_found','f3_avg2h','f3_avg6h','f3_avg24h', ...
        'f4','f4_found','f4_avg2h','f4_avg6h','f4_avg24h', ...
        'f5','f5_found','f5_avg2h','f5_avg6h','f5_avg24h', ...
        'f6','f6_found','f6_avg2h','f6_avg6h','f6_avg24h', ...
        'hourSin','hourCos'};

    if size(X, 2) ~= numel(predictorNames)
        error('Expected 48 predictor columns; received %d.', size(X, 2));
    end

    inputTable = array2table(X, 'VariableNames', predictorNames);

    % The exported MAT file contains the Regression Learner wrapper.
    if isprop(S.trainedModel, 'RegressionGP')
        y = predict(S.trainedModel.RegressionGP, inputTable);
    elseif isstruct(S.trainedModel) && isfield(S.trainedModel, 'RegressionGP')
        y = predict(S.trainedModel.RegressionGP, inputTable);
    else
        error('trainedModel does not contain the expected RegressionGP model.');
    end
end
