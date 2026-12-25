# STATUS · RyeYen 第二轮
已接手（2026-12-25 10:32，北京时间）。CPU分析、报告，主实验端负责GPU、训练、选型。本次 main = c219e9707009e3138ed6f27659f534508f18dcc5；P0冻结 = 986bcbcd323c0ec1b4b51073ce23ad6f7e569fa7。
- P0 DONE：600行，全组每100；按任务/seen/unseen完成ASP vs on/random。9胜9负、70/80和14/20核对通过，任务9重点查40/41/44。
- P1 PARTIAL：21新回合，timing 4对，random17 5/100、random27 6/100，共同5。已生成真实配对统计与图表。NEED：results/round2/episodes.csv 继续追加完整回合，timing先补4:40 on及5:40 off；新种子各100及同批context7 ASP/基线（至少相同task/state一对）。缺项不合并或填零。
- P2 NEED：results/round2/goal/*.csv、object/*.csv 尚无，至少一帧16区域及完整特征/full/action偏差列，目标训练240、验证80回合/套件。只检查到达的合法训练与验证数据，不动独立测试。
- 下次更新：约10:36定时核查，只有出现实质新增配对/新分片才增补报告；不反复生成同一结果。