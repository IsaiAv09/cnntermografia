function [filePaths, labels, patientIDs] = collectDataset(rootFolder)

classes = {'Healthy','Sick'};
filePaths  = {};
labels     = categorical;
patientIDs = strings(0,1);

for c = 1:numel(classes)
    className = classes{c};
    classFolder = fullfile(rootFolder, className);

    if ~isfolder(classFolder)
        error('No existe la carpeta: %s', classFolder);
    end

    d = dir(classFolder);
    d = d([d.isdir]);
    d = d(~ismember({d.name},{'.','..'}));

    for p = 1:numel(d)
        patientFolder = fullfile(classFolder, d(p).name);
        txtFiles = dir(fullfile(patientFolder, '*.txt'));

        for k = 1:numel(txtFiles)
            filePaths{end+1,1} = fullfile(patientFolder, txtFiles(k).name); %#ok<AGROW>
            labels(end+1,1)    = categorical(string(className)); %#ok<AGROW>
            patientIDs(end+1,1)= string([className '_' d(p).name]); %#ok<AGROW>
        end
    end
end

labels = categorical(labels, classes);

end