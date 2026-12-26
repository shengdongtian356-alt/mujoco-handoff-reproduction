import sys,json,html,csv
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from scipy.stats import binomtest

METHODS=['root','box','sdp_hybrid','hybrid','sdp_partition']
LABELS={'root':'原位置球判据','box':'强化逐边对照','sdp_hybrid':'公开矩阵盒 SDP 适配','hybrid':'共享几何在线认证','sdp_partition':'矩阵盒＋共享位置分区（追加对照）'}

def main():
    base=ROOT/'validation_v2';a=json.loads((base/'aggregate.json').read_text('utf8'));assert a['complete']
    extra=json.loads((ROOT/'partition_closed_loop/aggregate.json').read_text('utf8'));assert extra['complete']
    rows=a['results']+extra['results'];seeds=sorted({r['seed'] for r in rows});by={(r['seed'],r['mode']):r for r in rows}
    dep=json.loads((ROOT/'physical_departure_audit.json').read_text('utf8'));assert dep['complete'];departure={(r['seed'],r['mode']):r for r in dep['rows']}
    def folder(s,mode):return (ROOT/'partition_closed_loop' if mode=='sdp_partition' else base)/str(s)/mode
    summary={}
    for mode in METHODS:
        rs=[by[s,mode] for s in seeds];qs=[q for s in seeds for q in json.loads((folder(s,mode)/'gate_queries.json').read_text('utf8'))]
        summary[mode]=dict(tasks=len(rs),complete=sum(r['success'] for r in rs),departed=sum(r['departed'] for r in rs),nominal_false_accept=sum(r['false_accept'] for r in rs),
            constraint_violating_tasks=sum(any(r['violations'].values()) for r in rs),queries=len(qs),accepted=sum(q['certified'] for q in qs),
            overruns=sum(q['overrun'] for q in qs),median_query_s=float(np.median([q['wall_s'] for q in qs])) if qs else None,
            recovered_fast_root_queries=sum(q['certified'] and q.get('recovered_root',False) for q in qs),selected_tasks=sum(r['candidate'] is not None for r in rs))
    pairs={}
    for mode in [m for m in METHODS if m!='hybrid']:
        wins=sum(by[s,'hybrid']['success'] and not by[s,mode]['success'] for s in seeds);loss=sum(by[s,mode]['success'] and not by[s,'hybrid']['success'] for s in seeds)
        pairs[mode]=dict(wins=wins,losses=loss,ties=len(seeds)-wins-loss,exploratory_exact_mcnemar_p=float(binomtest(wins,wins+loss,.5).pvalue) if wins+loss else 1.,
                interpretation='Small paired sample; exploratory raw p, no multiple-comparison correction, not a publication-wide superiority claim.')
    out=dict(complete=True,methods=summary,paired=pairs,all_worlds=seeds);save(ROOT/'summary.json',out)
    with (ROOT/'task_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['seed','family','method','success','candidate','release_s','physical_departure_s','settled_after_departure_s','departed','post_hold_s','fleet_progress','violating_constraints','queries','overruns']);writer.writeheader()
        for r in rows:
            d=departure[r['seed'],r['mode']]
            writer.writerow(dict(seed=r['seed'],family=r['family'],method=r['mode'],success=r['success'],candidate=r['candidate'],release_s=r['release_time'],physical_departure_s=d['physical_departure_s'],settled_after_departure_s=d['settled_after_physical_departure_s'],departed=r['departed'],post_hold_s=r['post_good_duration'],fleet_progress=r['fleet_progress_fraction'],violating_constraints=sum(r['violations'].values()),queries=r['queries'],overruns=r['budget_overruns']))
    data=ROOT/'data';data.mkdir(exist_ok=True)
    for seed in seeds:
        world=dict(seed=seed,methods={})
        for mode in METHODS:
            path=folder(seed,mode);sc=json.loads((path/'scenario.json').read_text('utf8'));r=by[seed,mode]
            with np.load(path/'trajectory.npz') as z:
                take=np.arange(0,len(z['time']),2)
                d={key:np.round(z[key][take],5).tolist() for key in ['time','state','weights','alpha','support','power','wheel_angles','height','camera','camera_axis']}
            d.update(summary=r,scenario=sc);world['methods'][mode]=d
        (data/f'{seed}.js').write_text('window.WORLD='+json.dumps(world,ensure_ascii=False,separators=(',',':'))+';',encoding='utf8')
    representative=next((s for s in seeds if by[s,'hybrid']['success'] and not by[s,'box']['success'] and not by[s,'root']['success']),next((s for s in seeds if by[s,'hybrid']['success'] and not by[s,'root']['success']),seeds[0]))
    table=''.join(f'<tr><td>{LABELS[m]}</td><td>{summary[m]["complete"]}/{len(seeds)}</td><td>{summary[m]["constraint_violating_tasks"]}</td><td>{summary[m]["recovered_fast_root_queries"]}</td><td>{1000*summary[m]["median_query_s"]:.1f} ms</td></tr>' for m in METHODS)
    worlds=''.join(f'<tr><td>{s} / {by[s,"root"]["family"]}</td>'+''.join(f'<td>{"完成" if by[s,m]["success"] else "未按期完成"} / {"—" if by[s,m]["release_time"] is None else str(by[s,m]["release_time"])+"s"}</td>' for m in METHODS)+'</tr>' for s in seeds)
    opts=''.join(f'<option value="{s}" {"selected" if s==representative else ""}>{s} · {by[s,"root"]["family"]}</option>' for s in seeds)
    cards=''.join(f'<article><h3>{LABELS[m]}</h3><canvas id="scene_{m}" width="940" height="480"></canvas><canvas id="plot_{m}" width="940" height="110"></canvas><div id="metric_{m}" class="metrics"></div></article>' for m in METHODS)
    cards+='<article><h3>这一组回放在检验什么？</h3><p>① 共同规划器选择同一个候补及接近路径。这里检验的是在线交接认证，不靠换一辆更容易接入的车制造优势。</p><p>② 由已经收到的历史状态包、执行器限制与已知高程，包住下一保持区间内可能的位置。一个车辆坐标同时影响全部相邻边。</p><p>③ 认证整个新旧权重区间的保留支撑；证明未通过或超100ms，就暂停权重推进，车辆继续受实际反馈驱动。</p><p>④ 旧成员达到释放条件后真实驶离，替补继续反馈控制。完成判定同时检查期限、物理驶离、稳定保持及所有车辆推进。</p><p class="note">默认示例43003：共享方法23.6s释放、34.1s实际离队；强化逐边57.6s才释放，截止28s。每一个失败世界都可以从下拉框查看。固定步长仿真时钟与CPU接受看门狗分开；这不是实车硬实时调度证明。</p></article>'
    template=(ROOT/'analysis_tools/report_template.html').read_text('utf8')
    for key,val in {'TABLE':table,'WORLDS':worlds,'OPTIONS':opts,'CARDS':cards,'SEED':str(representative),'METHODS':json.dumps(METHODS),'N':str(len(seeds))}.items():template=template.replace('@@'+key+'@@',val)
    (ROOT/'report.html').write_text(template,encoding='utf8')
    g=json.loads((ROOT/'strong_geometry/results.json').read_text('utf8'));assert g['complete']
    static_names={'root':'原位置球','independent':'强化逐边','matrix_cube':'矩阵盒 SDP','matrix_cube_partition':'矩阵盒＋共享位置分区','shared_full':'完整共享几何认证'}
    static_table=''.join(f'<tr><td>{static_names[m]}</td><td>{v["certified"]}/48</td><td>{v["within_budget"]}/48</td></tr>' for m,v in g['summary'].items())
    template=template.replace('@@STATIC@@',static_table)
    (ROOT/'report.html').write_text(template,encoding='utf8')
    md=f'''# 这一轮实际验收结果

全新冻结世界：{len(seeds)}；预先冻结4种方法，48次65秒闭环执行。看到静态强对照结果后，另声明并完整运行12次矩阵盒共享分区对照；总共60次执行，但只有12个独立世界。追加对照不是原先预注册的第五方法。开发失败/中止批次不计入这些数字。

| 方法 | 完整任务 | 物理监测违规任务 | 认证调用中位耗时 |
|---|---:|---:|---:|
'''+''.join(f'| {LABELS[m]} | {summary[m]["complete"]}/{len(seeds)} | {summary[m]["constraint_violating_tasks"]} | {1000*summary[m]["median_query_s"]:.1f}ms |\n' for m in METHODS)
    md+='\n## 如何判断闭环收益\n\n同一候选和接近轨迹、相同模型/外生丢包随机数；分叉后数据包由各自实际状态生成。完整任务需要截止前释放、真实驶离、持续保持、服务人数、全部车辆推进及全部监测物理约束。不能用alpha=1或一次证书通过替代。\n\n'
    md+='\n'.join(f'- 相对{LABELS[m]}：新方法赢{p["wins"]}例，输{p["losses"]}例，平{p["ties"]}例；探索性原始配对p={p["exploratory_exact_mcnemar_p"]:.4g}。' for m,p in pairs.items())
    md+='\n\n## 贡献边界\n\n如果强化逐边或SDP一样好甚至更好，也计入结论。结果支持特定任务/实现/计算预算内的作用，不证明所有已有控制器都更差。新方法恢复的是快速原判据拒绝的在线证明；单次恢复数量不能当作完整任务增益。公开SDP是原文式(7)核心在同任务的适配。没有实车实验、未知定位误差保证、完整3D刚性或连续碰撞安全定理。\n\n论文排版和正文后续在Overleaf处理，本阶段只交付研究证据和可复查代码。\n'
    md+='\n## 强静态验证\n\n|方法|完整证明|含检查2秒内接受|\n|---|---:|---:|\n'+''.join(f'|{static_names[m]}|{v["certified"]}/48|{v["within_budget"]}/48|\n' for m,v in g['summary'].items())
    md+='\n矩阵盒＋分区与完整共享认证都是35/48，不能宣称认证数量领先强分区对照。双方共同恢复的12例中，实际总求证耗时中位数分别0.598s与0.401s；单例也有新方法较慢。这个静态方法与在线9/10维部分顶点版本分别命名，不混淆。全部140份静态PASS证书完成审计。\n'
    md+='\n## 机制与离线反查\n\n共享变量消融只拆分同一车辆坐标的边副本，保留同一个非线性余项、物理包络、候选和控制。43003中共享完成，拆分后不释放；该消融仅是事后单例。独立副本的仿射下界中找到了精确负二次型−0.00032464，并记录了同一坐标同时要求±1的矛盾。它是虚构的放松几何，不是物理危险状态。\n\n对全部379份新接受证书反查：强化逐边方法在离线重放中也全部认证。因而这批车辆状态没有证明“只有共享方法能认证”。第一份恢复证书逐世界进行2秒预算的矩阵盒离线重放，6份也全部认证，耗时0.219–0.604秒（仅几何求证，不含物理包络）。这说明本轮闭环优势受100ms预算、求证开销和随后实际运动影响；不能把某实现的超时外推成所有逐边/SDP实现必然失败。\n\n全部完成任务另通过物理离队后至少8秒稳定保持检查；不是仅在连接归零前算出8秒。放入独立目录后，默认43003完整复跑并通过轨迹审计，释放22.9秒而非原23.6秒，说明机器运行耗时会影响进度，成功任务可复现但时间不逐位相同。9个新数学/实现测试通过。\n'
    (ROOT/'RESULTS.md').write_text(md,encoding='utf8');print(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
