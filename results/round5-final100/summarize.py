import json
from pathlib import Path
def render(d):
    a,b=d['v5'],d['full']
    n=d['paired']
    lines=[f"# {'最终结果' if d['finished'] else '进行中 · 暂勿下结论'}",f"已归档 {d['episodes']}/200 回合，以下仅统计 {n}/100 个完整配对。", '|指标|ASP V5|Full KV|\n|---|---:|---:|']
    lines[-1]+=f"\n|成功|{a['success']}/{n} ({a['success']/n:.1%})|{b['success']}/{n} ({b['success']/n:.1%})|"
    for k,name in [('mean_episode_ms_per_step','推理 ms/步'),('prefill_ms','预填充 ms'),('p95_ms','全部步 P95 ms'),('mean_steps','平均步数'),('visual_skip_pct','视觉位置跳过 %'),('mean_peak_mib','峰值显存 MiB')]:
        lines[-1]+=f'\n|{name}|{a[k]:.2f}|{b[k]:.2f}|'
    for k,label in [('full','本轮 Full KV'),('history_v2','历史 V2'),('history_original','历史 VLA-Cache')]:
        x=d['vs_'+k]
        lines.append(f"相对{label}，V5 {x['wins']} 胜 {x['losses']} 负，双方成功 {x['both_success']} 次、双方失败 {x['both_fail']} 次。成功率差 {x['difference_pp']:+.2f} 个百分点。")
        if d['finished'] and k=='full':
            lines.append(f"任务内配对重采样 95% 区间为 {x['bootstrap95_pp']} 个百分点，双侧精确 McNemar p = {x['mcnemar_exact_two_sided']:.4g}。")
    lines.append(f"本轮 Full KV 与历史 Full KV 成败一致 {d['full_outcome_matches']}/{n}，整条执行命令序列一致 {d['full_cmd_matches']}/{n}。")
    lines.append(f"V5 每步推理耗时相对 Full KV 变化 {(a['mean_episode_ms_per_step']/b['mean_episode_ms_per_step']-1):+.1%}。仅依据这组固定起点无法判定性能上限。")
    Path(__file__).with_name('RESULTS.md').write_text('\n\n'.join(lines)+'\n')
if __name__=='__main__':render(json.loads(Path(__file__).with_name('progress.json').read_text()))
