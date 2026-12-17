function [S, leakNodeIDs, sensorNodeIDs] = build_S(inpFile,leakEmitterCoeff)
% build_S Sensitivity
% 从 EPANET inp 文件构建单位漏量灵敏度矩阵 S
%
% 输入：
%   inpFile         : inp 文件路径，例如 "Net1.inp"
%   leakEmitterCoeff: 数值 泄露系数 1.0
% 输出：
%   S             : 单位漏量灵敏度矩阵，[泄漏节点数 × 传感器数 × 时间步数]
%   leakNodeIDs   : 泄漏节点名称
%   sensorNodeIDs : 传感器节点名称

% normalResult = d.getComputedTimeSeries; % 运行水力仿真，输出时序结果
% %% normalResult 内容：
% %           Time: [25×1 double]
% %       Pressure: [25×97 single]
% %         Demand: [25×97 single]
% %           Head: [25×97 single]
% %    NodeQuality: [25×97 single]
% %           Flow: [25×119 single]
% %       Velocity: [25×119 single]
% %       HeadLoss: [25×119 single]
% %         Status: [25×119 single]
% %        Setting: [25×119 single]
% %   ReactionRate: [25×119 single]
% % FrictionFactor: [25×119 single]
% %    LinkQuality: [25×119 single]
% %   EnergyReport: [1×1 struct]
% %      StatusStr: {25×119 cell}
% 
% %% P_normal_all 矩阵维度：[仿真时间步长, 管网总节点数]
% P_normal_all = normalResult.Pressure;   % 全部节点、全仿真时段压力矩阵
if nargin < 2
    leakEmitterCoeff = 1.0;
end

% ===============================
% 1. 读取 EPANET inp 文件
% ===============================
d = epanet(inpFile);
% 获取所有节点及类型
allNodeIDs = d.getNodeNameID;
nodeTypes = d.getNodeType;

%% EPANET 中通常：Junction 是普通用水节点 ; Reservoir / Tank 不建议作为泄漏节点
% 找到所有 JUNCTION 节点
leakNodeIndex = find(strcmp(nodeTypes, 'JUNCTION'));
leakNodeIDs = allNodeIDs(leakNodeIndex);
% 这里默认候选传感器位置也是所有 Junction 节点
% Junction：用水节点（配水点，用户用水，唯一允许泄漏）
% Reservoir：水库/外部水源（压力恒定，不设泄漏）
% Tank：水塔/储水箱（水源设施，不模拟泄漏）
sensorNodeIndex = leakNodeIndex;
sensorNodeIDs = allNodeIDs(sensorNodeIndex);


%% 灵敏度矩阵（单位漏量）
% S 大小：泄漏节点数 × 传感器数 × 时间步数
numLeakEvents = length(leakNodeIndex);
numSensors = length(sensorNodeIndex);
% ===============================
% 2. 正常工况仿真
% ===============================
normalResult = d.getComputedTimeSeries;
P_normal = normalResult.Pressure(:, sensorNodeIndex);
D_normal = normalResult.Demand;             % 全部节点需水量（基准×模式）
nTime = numel(normalResult.Time);           % 时间步数动态获取
S = zeros(numLeakEvents, numSensors, nTime);


% ===============================
% 3. 逐个节点模拟泄漏
% ===============================

for i = 1:numLeakEvents

    % 当前泄漏节点
    leakIdx = leakNodeIndex(i);

    % 清空所有节点 emitter，避免上一次泄漏影响下一次
    for n = 1:length(allNodeIDs)
        d.setNodeEmitterCoeff(n, 0);
    end

    % 在当前节点设置泄漏
    d.setNodeEmitterCoeff(leakIdx, leakEmitterCoeff);

    % 泄漏工况仿真
    leakResult = d.getComputedTimeSeries;
    P_leak = leakResult.Pressure(:, sensorNodeIndex);
    D_leak = leakResult.Demand(:, leakIdx);   % 泄漏节点需水量
    Q_leak = D_leak - D_normal(:, leakIdx);   % 实际漏失流量 = 泄漏 − 正常
    disp(Q_leak);
    Q_leak = max(Q_leak, 0);                  % 数值保险

    % ===============================
    % 4. 计算响应幅值  时刻t
    % ===============================
    % 方式1：绝对压力变化
    for t = 1:nTime
        deltaP = abs(P_leak(t, :) - P_normal(t, :));
        if Q_leak(t) > 1e-6
            S(i, :, t) = deltaP / Q_leak(t);   % 除以实际漏量，而非泄漏系数
        else
            S(i, :, t) = 0;                    % 无压节点漏量为0，响应置0
        end
    end

    fprintf("完成泄漏事件 %d/%d：节点 %s\n", ...
        i, numLeakEvents, leakNodeIDs{i});
end

% 恢复所有 emitter 为 0
for n = 1:length(allNodeIDs)
    d.setNodeEmitterCoeff(n, 0);
end

d.unload;


end
