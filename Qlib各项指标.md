下面是日志里各项指标的含义（按出现顺序）：

- IC：信息系数，预测分数与真实收益的皮尔逊相关系数。越大越好。
- ICIR：IC 的信息比率，通常是 IC 的均值 / 标准差。衡量 IC 的稳定性，越大越好。
- Rank IC：等级相关（Spearman），用排名而非数值相关，抗异常值。越大越好。
- Rank ICIR：Rank IC 的稳定性指标（均值 / 标准差），越大越好。


回测分析中的风险统计：

- mean：日均收益（或日均超额收益）。
- std：收益波动率（日度标准差）。
- annualized_return：年化收益率。
- information_ratio：信息比率，常用为年化超额收益 / 年化波动。
- max_drawdown：最大回撤，越接近 0 越好（负值越小越好）。


“benchmark return / excess return（with/without cost）”：

- benchmark return(1day)：基准收益的统计。
- nexcess return without cost(1day)：相对基准的超额收益（不计交易成本）。
- nexcess return with cost(1day)：相对基准的超额收益（计入交易成本）。


指标分析中的：
- nffr：满仓率（Full Fund Ratio），资金使用比例，1.0 表示全仓。
- pa：平均持仓天数（Position Avg duration）。
- pos：平均持仓比例（Position ratio）。