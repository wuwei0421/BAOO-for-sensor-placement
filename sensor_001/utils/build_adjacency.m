function [Adj, nodeIDs] = build_adjacency(inpFile, nodeIDs)
% build_adjacency  从 EPANET inp 文件构建 Junction 节点间的邻接矩阵
%
% 输入：
%   inpFile - EPANET inp 文件路径（如 'networks\Net1.inp'）
%   nodeIDs - （可选）候选 Junction 节点 ID 顺序（cell 数组）。
%             建议直接传数据集里的 sensorNodeIDs / leakNodeIDs，
%             保证 Adj 的行列顺序与 S/R 对齐。省略时按 inp 文件中
%             [JUNCTIONS] 段的出现顺序解析。
% 输出：
%   Adj     - n×n 邻接矩阵（0/1，无向；Adj(i,j)=1 表示 i、j 由一根管道直接相连）
%   nodeIDs - 节点 ID 顺序（与 Adj 行列对应）
%
% 说明：
%   - 只统计 [PIPES] 段、且两端都是 Junction 节点的连接；
%     如需把水泵/阀门也视为"直接相连"，修改 linkSections 即可。
%   - 节点 ID 匹配不区分大小写（EPANET 约定）。

    linkSections = {'PIPES'};

    if nargin < 2 || isempty(nodeIDs)
        nodeIDs = parseJunctionIDs(inpFile);
    end

    n = numel(nodeIDs);
    idMap = containers.Map(upper(nodeIDs), 1:n);

    %% ================= 第一遍：收集所有管段连接 =================
    pairs = cell(0, 2);
    fid = fopen(inpFile, 'r');
    if fid < 0
        error('build_adjacency: 无法打开文件 %s', inpFile);
    end

    curSection = '';
    try
        while true
            line = fgetl(fid);
            if ~ischar(line); break; end

            % 去掉注释（分号之后的内容）
            c = strfind(line, ';');
            if ~isempty(c); line = line(1:c(1)-1); end
            line = strtrim(line);
            if isempty(line); continue; end

            % 段标题
            if line(1) == '['
                cb = strfind(line, ']');
                if ~isempty(cb)
                    curSection = upper(strtrim(line(2:cb(1)-1)));
                end
                continue;
            end

            if any(strcmp(curSection, linkSections))
                toks = regexp(line, '\s+', 'split');
                toks = toks(~cellfun(@isempty, toks));
                if numel(toks) >= 3
                    pairs(end+1, :) = {toks{2}, toks{3}}; %#ok<AGROW>
                end
            end
        end
    catch ME
        fclose(fid);
        rethrow(ME);
    end
    fclose(fid);

    %% ================= 构建邻接矩阵 =================
    Adj = zeros(n, n);
    for k = 1:size(pairs, 1)
        a = upper(pairs{k,1});
        b = upper(pairs{k,2});
        if idMap.isKey(a) && idMap.isKey(b)
            i = idMap(a);
            j = idMap(b);
            Adj(i, j) = 1;
            Adj(j, i) = 1;
        end
    end

end

%% ================= 辅助函数：按文件顺序解析 Junction ID =================
function nodeIDs = parseJunctionIDs(inpFile)
    fid = fopen(inpFile, 'r');
    if fid < 0
        error('build_adjacency: 无法打开文件 %s', inpFile);
    end

    nodeIDs = {};
    curSection = '';
    try
        while true
            line = fgetl(fid);
            if ~ischar(line); break; end

            c = strfind(line, ';');
            if ~isempty(c); line = line(1:c(1)-1); end
            line = strtrim(line);
            if isempty(line); continue; end

            if line(1) == '['
                cb = strfind(line, ']');
                if ~isempty(cb)
                    curSection = upper(strtrim(line(2:cb(1)-1)));
                end
                continue;
            end

            if strcmp(curSection, 'JUNCTIONS')
                toks = regexp(line, '\s+', 'split');
                nodeIDs{end+1} = toks{1}; %#ok<AGROW>
            end
        end
    catch ME
        fclose(fid);
        rethrow(ME);
    end
    fclose(fid);
end
