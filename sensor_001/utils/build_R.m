function [R, leakNodeIDs, sensorNodeIDs] = build_R(inpFile,leakEmitterCoeffArray,perturbation)
% build_R 残差 Residual
% 从 EPANET inp 文件构建泄漏响应矩阵 R 
%
% 输入：
%   inpFile         : inp 文件路径，例如 "Net1.inp"
%   leakEmitterCoeffArray: 数值 泄露系数 1.0
% 输出：
%   R             : 灵敏度矩阵，大小 = 泄漏节点数 × 传感器数 × 时间 × 泄露系数数量
%   leakNodeIDs   : 泄漏节点名称
%   sensorNodeIDs : 传感器节点名称

% %% P_normal_all 矩阵维度：[仿真时间步长, 管网总节点数]
% P_normal_all = normalResult.Pressure;   % 全部节点、全仿真时段压力矩阵
if nargin < 2
    leakEmitterCoeffArray = 1.0;
end
if nargin < 3
    perturbation = false;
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


%% 响应矩阵
% R矩阵的大小定义
numLeakEvents = length(leakNodeIndex);
numSensors = length(sensorNodeIndex);
% ===============================
% 2. 正常工况仿真
% ===============================
normalResult = d.getComputedTimeSeries;
P_normal_all = normalResult.Pressure;

% 只取候选传感器节点压力
P_normal = P_normal_all(:, sensorNodeIndex);
nTime = numel(normalResult.Time);           % 时间步数动态获取
R = zeros(numLeakEvents, numSensors, nTime, length(leakEmitterCoeffArray));


% ===============================
% 3. 逐个节点模拟泄漏
% ===============================

for LEC = 1:length(leakEmitterCoeffArray)
    leakEmitterCoeff = leakEmitterCoeffArray(LEC);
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
        P_leak_all = leakResult.Pressure;
        P_leak = P_leak_all(:, sensorNodeIndex);

        noise_leak = zeros(size(P_leak));
        if perturbation
            mu = 0;             % 高斯均值固定为0
            sigma = 0.005;       % 压力测量噪声标准差，按需修改大小
            noise_leak = mu + sigma * randn(size(P_leak));
        end
        P_leak_pert = P_leak + noise_leak;
        % ===============================
        % 4. 计算响应幅值  时刻t
        % ===============================
        % 方式1：绝对压力变化
        for t = 1:nTime
            deltaP = abs(P_leak_pert(t, :) - P_normal(t,:));
            R(i,:,t,LEC) = deltaP;
        end
    
        fprintf("完成泄漏事件 %d/%d：节点 %s  泄露系数: %.1f\n", ...
            i, numLeakEvents, leakNodeIDs{i},leakEmitterCoeff);
    end


end



% 恢复所有 emitter 为 0
for n = 1:length(allNodeIDs)
    d.setNodeEmitterCoeff(n, 0);
end

d.unload;


end
