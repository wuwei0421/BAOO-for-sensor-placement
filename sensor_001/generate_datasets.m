function outputFiles = generate_datasets(outputDir,networkNames)
% Regenerate S and R from the bundled INP models and EPANET-MATLAB Toolkit.
% Writes to generated_data by default; the manuscript's data/ is untouched.
    root = fileparts(mfilename('fullpath'));
    toolkitDir = fullfile(root,'third_party','epanet_matlab_toolkit');
    assert(exist(fullfile(toolkitDir,'epanet.m'),'file')==2, ...
        'Bundled EPANET-MATLAB Toolkit is missing.');
    oldPath = path;
    pathCleanup = onCleanup(@() path(oldPath)); %#ok<NASGU>
    addpath(fullfile(root,'utils'),genpath(toolkitDir));
    assert(~isempty(which('epanet')), ...
        'EPANET-MATLAB Toolkit could not be loaded.');

    if nargin < 1 || isempty(outputDir)
        outputDir = fullfile(root,'generated_data');
    end
    if ~exist(outputDir,'dir')
        mkdir(outputDir);
    end
    workDir = fullfile(outputDir,'epanet_work');
    if ~exist(workDir,'dir')
        mkdir(workDir);
    end
    addpath(workDir);

    cfg = experiment_config();
    if nargin < 2 || isempty(networkNames)
        selected = 1:numel(cfg.Networks);
    else
        assert(iscellstr(networkNames) || isstring(networkNames), ...
            'networkNames must be a string array or cell array of names.');
        selected = find(ismember({cfg.Networks.Name},cellstr(networkNames)));
        assert(numel(selected)==numel(networkNames), ...
            'One or more requested network names were not found.');
    end
    leakEmitterCoeff = 1.0;
    leakEmitterCoeffArray = [0.5 0.7 0.9 1.5 2];
    perturbation = false;
    outputFiles = cell(numel(selected),1);
    for i = 1:numel(selected)
        net = cfg.Networks(selected(i));
        [~,inpName,inpExt] = fileparts(net.InpFile);
        inpName = [inpName inpExt];
        outputFiles{i} = fullfile(outputDir,[net.Name '_data_set.mat']);
        assert(~exist(outputFiles{i},'file'), ...
            'Output already exists: %s',outputFiles{i});
        assert(exist(net.InpFile,'file')==2, ...
            'Network file is missing: %s',net.InpFile);
        copyfile(net.InpFile,fullfile(workDir,inpName),'f');
        assert(strcmpi(which(inpName),fullfile(workDir,inpName)), ...
            'EPANET did not select the working copy of %s',inpName);
        [S, leakNodeIDs, sensorNodeIDs] = ...
            build_S(inpName,leakEmitterCoeff);
        [R, leakIDs_R, sensorIDs_R] = ...
            build_R(inpName,leakEmitterCoeffArray,perturbation);
        assert(isequal(leakNodeIDs,leakIDs_R) && ...
            isequal(sensorNodeIDs,sensorIDs_R), ...
            'S and R node orders differ for %s',net.Name);
        Adj = build_adjacency(net.InpFile,sensorNodeIDs);
        t = size(R,3);
        save(outputFiles{i},'S','R','leakNodeIDs','sensorNodeIDs', ...
            't','leakEmitterCoeffArray','Adj','-v7.3');
        fprintf('Saved %s\n',outputFiles{i});
    end
end
