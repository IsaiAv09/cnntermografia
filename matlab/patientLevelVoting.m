function [patientTrue, patientPred, patientList] = patientLevelVoting(patientIDs, YTrue, YPred)

patientList = unique(patientIDs);
patientTrue = categorical(strings(numel(patientList),1));
patientPred = categorical(strings(numel(patientList),1));

for i = 1:numel(patientList)
    mask = patientIDs == patientList(i);

    trueLabels = YTrue(mask);
    predLabels = YPred(mask);

    % etiqueta real del paciente
    patientTrue(i) = mode(trueLabels);

    % votacion mayoritaria de predicciones
    patientPred(i) = mode(predLabels);
end

end