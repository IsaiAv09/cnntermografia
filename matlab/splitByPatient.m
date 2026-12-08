function [trainIdx, valIdx, testIdx] = splitByPatient(labels, patientIDs, trainRatio, valRatio, testRatio)

if abs(trainRatio + valRatio + testRatio - 1) > 1e-6
    error('Las proporciones deben sumar 1.');
end

trainIdx = false(size(labels));
valIdx   = false(size(labels));
testIdx  = false(size(labels));

classes = categories(labels);

for c = 1:numel(classes)
    thisClass = classes{c};

    classMask = labels == thisClass;
    uniquePatients = unique(patientIDs(classMask));
    nPatients = numel(uniquePatients);

    perm = randperm(nPatients);
    uniquePatients = uniquePatients(perm);

    nTrain = round(trainRatio * nPatients);
    nVal   = round(valRatio   * nPatients);
    nTest  = nPatients - nTrain - nVal;

    trainPatients = uniquePatients(1:nTrain);
    valPatients   = uniquePatients(nTrain+1:nTrain+nVal);
    testPatients  = uniquePatients(nTrain+nVal+1:end);

    trainIdx = trainIdx | ismember(patientIDs, trainPatients);
    valIdx   = valIdx   | ismember(patientIDs, valPatients);
    testIdx  = testIdx  | ismember(patientIDs, testPatients);
end

end