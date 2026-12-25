# STATUS · RyeYen 第二轮
2026-12-26 04:02（北京时间），P0冻结986bcbc；P1快照e51bad3cb7d09fc3dd1247ec12a273708c202712，完整 CSV 960 行，P1 Spatial 560 行。
- P0 DONE：600回合、9胜9负，已交付。
- P1：random三种子各100回合完整，89/89/85成功；context7 ASP 86/100完成，仍缺同批ASP对照。timing on/off 完整100对，on−off 总+0.45ms、prefill−5.18ms、其他+5.64ms，整体未加速。rule 首批60对，rule−on 总+11.11ms、prefill−0.07ms、其他+11.18ms；相同60状态成功53/52，仍为部分结果。
- NEED：等 rule 完整或同批 ASP 对照；仅CPU，不开GPU，不改main。
- P2 暂缓；本轮 --p1-only 排除400行跨套件闭环及 P2 标签分析。
- 实质新同批数据到达后更新。
