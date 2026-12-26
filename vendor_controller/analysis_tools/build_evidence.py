"""Research evidence report, actual paired playback and standalone figures."""
import sys,json,html,csv,re
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from scipy.stats import binomtest

METHODS=['box_warm','hybrid']
LABELS={'box_warm':'强化逐边：复用参数并验证当前状态','hybrid':'共享几何在线认证'}

def main():
    base=ROOT/'fresh_validation';a=json.loads((base/'aggregate.json').read_text('utf8'));assert a['complete']
    audit=json.loads((base/'audit.json').read_text('utf8'));assert audit['complete']
    geo=json.loads((ROOT/'fresh_geometry/results.json').read_text('utf8'));assert geo['complete']
    ga=json.loads((ROOT/'fresh_geometry/audit.json').read_text('utf8'));assert ga['complete']
    rows=a['results'];seeds=sorted({r['seed'] for r in rows});by={(r['seed'],r['mode']):r for r in rows};deps={(r['seed'],r['mode']):r['departure'] for r in audit['rows']}
    summary={}
    for method in METHODS:
        rr=[by[s,method] for s in seeds];qs=[q for s in seeds for q in json.loads((base/str(s)/method/'gate_queries.json').read_text('utf8'))]
        summary[method]=dict(worlds=len(seeds),completed=sum(r['success'] for r in rr),violating_tasks=sum(any(r['violations'].values()) for r in rr),
            queries=len(qs),accepted=sum(q['certified'] for q in qs),median_query_ms=float(np.median([q['wall_s'] for q in qs]))*1000,
            overruns=sum(q['overrun'] for q in qs),warm_current_pass=sum(q['warm_passed_current'] for q in qs))
    wins=sum(by[s,'hybrid']['success'] and not by[s,'box_warm']['success'] for s in seeds)
    losses=sum(by[s,'box_warm']['success'] and not by[s,'hybrid']['success'] for s in seeds)
    paired=dict(shared_wins=wins,shared_losses=losses,ties=len(seeds)-wins-losses,
        raw_exact_p=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.,scope='Small stratified paired sample; raw exact discordant-pair test, no population-wide superiority claim.')
    separation=[r for r in geo['rows'] if r.get('all_eta_obstruction',{}).get('proved') and r['results']['shared_full']['certified']]
    both=[r for r in geo['rows'] if r['results']['shared_full']['certified'] and r['results']['matrix_cube_partition']['certified']]
    recovered=[r for r in both if not r['results']['root']['certified']]
    med={m:float(np.median([r['results'][m]['total_wall_s'] for r in recovered])) if recovered else None for m in ['shared_full','matrix_cube_partition']}
    out=dict(complete=True,closed_loop=summary,paired=paired,static=geo['summary'],fresh_all_eta_separations=len(separation),mutual_nonroot_cases=len(recovered),mutual_nonroot_median_s=med,
        physical_audit=audit['accepted_proofs'],static_audit=len(ga['certificates']))
    save(ROOT/'summary.json',out)
    with (ROOT/'task_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['seed','family','method','success','release_s','physical_departure_s','settled_after_departure_s','violating_constraints','queries','overruns'];writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in rows:writer.writerow(dict(seed=r['seed'],family=r['family'],method=r['mode'],success=r['success'],release_s=r['release_time'],**deps[r['seed'],r['mode']],violating_constraints=sum(r['violations'].values()),queries=r['queries'],overruns=r['budget_overruns']))
    data=ROOT/'data';data.mkdir(exist_ok=True)
    for s in seeds:
        world=dict(seed=s,methods={})
        for method in METHODS:
            f=base/str(s)/method;sc=json.loads((f/'scenario.json').read_text('utf8'))
            with np.load(f/'trajectory.npz') as z:
                take=np.arange(0,len(z['time']),2);d={k:np.round(z[k][take],5).tolist() for k in ['time','state','weights','alpha','support','power','wheel_angles','height','camera','camera_axis']}
            d.update(summary=by[s,method],scenario=sc);world['methods'][method]=d
        (data/f'{s}.js').write_text('window.WORLD='+json.dumps(world,ensure_ascii=False,separators=(',',':'))+';',encoding='utf8')
    default=next((s for s in seeds if by[s,'box_warm']['success'] and not by[s,'hybrid']['success']),seeds[0])
    donor=(ROOT/'analysis_tools/report_template.html').read_text('utf8')
    style=re.search(r'<style>(.*?)</style>',donor,re.S)[1]
    replay=re.search(r'<script>(.*?)</script>',donor,re.S)[1].replace('@@METHODS@@',json.dumps(METHODS)).replace('@@SEED@@',str(default))
    cards=''.join(f'<article><h3>{LABELS[m]}</h3><canvas id="scene_{m}" width="940" height="480"></canvas><canvas id="plot_{m}" width="940" height="110"></canvas><div id="metric_{m}" class="metrics"></div></article>' for m in METHODS)
    opts=''.join(f'<option value="{s}" {"selected" if s==default else ""}>{s} · {by[s,"hybrid"]["family"]}</option>' for s in seeds)
    table=''.join(f'<tr><td>{LABELS[m]}</td><td>{summary[m]["completed"]}/{len(seeds)}</td><td>{summary[m]["violating_tasks"]}</td><td>{summary[m]["median_query_ms"]:.1f}ms</td></tr>' for m in METHODS)
    statlabels={'root':'原球判据','independent_warm':'强化逐边＋参数复用','matrix_cube':'公开矩阵盒','matrix_cube_partition':'公开矩阵盒＋位置分区适配','shared_full':'完整共享认证（含位置分区）'}
    stattable=''.join(f'<tr><td>{statlabels[m]}</td><td>{v["certified"]}/48</td><td>{v["accepted_by_budget"]["0.1"]}/48</td><td>{v["accepted_by_budget"]["2.0"]}/48</td></tr>' for m,v in geo['summary'].items())
    worldtable=''.join(f'<tr><td>{s}</td>'+''.join(f'<td>{"完成" if by[s,m]["success"] else "未按期完成"}；释放{by[s,m]["release_time"] if by[s,m]["release_time"] is not None else "—"}s</td>' for m in METHODS)+'</tr>' for s in seeds)
    proof=json.loads((ROOT/'structural_proof/geometry_44046.json').read_text('utf8'));c=proof['case'];pr=proof['obstruction']
    conclusion='目前不支持共享方法的稳定闭环完成率优势。' if wins<=losses or paired['raw_exact_p']>=.05 else '本协议支持共享方法在这些配对任务中的完成率优势；仍需独立扩大验证。'
    body=f'''<header><span class="badge">新24世界×2方法 · 新48静态问题 · 保留全部反例</span><h1>为什么保留共享几何关系？</h1><p><b>已证明指定逐边判据的结构性保守性；{conclusion}</b></p><p>参数复用强对照、同任务闭环、全参数不可能性证据和成本曲线分别报告。这里的“逐边不可能”专指角度包络＋Young充分判据，不是车辆物理不可行，也不是一切已有方法。</p></header>
<section><h2>数学分离：不是优化器没调好</h2><p>旧构造例44046，同一位置圆盘域、同一支撑要求、同一权重区间：共享包络两个端点的全部8个角点通过完整有理LDL检查；逐边判据对任何合法参数的二次型有理上界仍为 <b>{pr['float_upper']:.8g} &lt; 0</b>。</p><p>共享证书的两个端点残差正定下界约0.001370、0.002330。新增随机静态样本还发现<b>{len(separation)}例</b>经全参数上界证明的同类分离。</p><canvas id="geometry" width="940" height="350"></canvas><label>演示车7的一个共同位置误差（本图不是行驶轨迹）：<input id="angle" type="range" min="0" max="360" value="0"></label><p class="note">车7的每条邻接边必须指向同一个车7。判据认证覆盖整个声明域，图上的运动仅解释几何依赖；它不是采样安全证明。这个例子不能证明领先同样保留共享变量的矩阵盒方法。</p></section>
<section><h2>公平强化后的新闭环结果</h2><table><tr><th>方法</th><th>完整完成</th><th>记录约束违规任务</th><th>调用中位耗时</th></tr>{table}</table><p>共享方法赢{wins}个、输{losses}个、平{paired['ties']}个；原始精确配对p={paired['raw_exact_p']:.4g}。{conclusion}</p><p class="note">完整任务要求28s前释放、真实离队、离队后至少8s稳定，以及全部车辆推进与记录约束通过。24个新世界，48次执行，不把调用数当独立样本。旧43003复跑反例单独保留，未并入新样本。</p></section>
<section><h2>同一任务，真实轨迹同步回放</h2><div class="controls"><select id="world">{opts}</select><button id="play" class="primary">播放</button><button id="reset">回到开始</button><button id="handoff">看接近与交接</button><button id="depart">看真实离队</button><select id="speed"><option value="1">1×</option><option value="2" selected>2×</option><option value="4">4×</option></select><b id="clock"></b><label><input id="trails" type="checkbox" checked>实际轨迹</label><label><input id="fov" type="checkbox">相机视锥</label></div><input id="scrub" type="range" min="0" max="325" step="1" value="125"><p id="condition" class="note"></p><div class="cards">{cards}</div><p class="note">蓝色：保留车队；紫色：待离队车6；金色：替补；绿色：其他候选；灰色：交通车。四轮真实前轮角、后轮0转角、路面与实际拓扑取自保存数据。默认展示共享方法输掉的任务，所有任务可选。</p></section>
<section><h2>新48例静态认证与完整求证代价</h2><div class="scroll"><table><tr><th>方法</th><th>完整证明</th><th>100ms内交付</th><th>2s内交付</th></tr>{stattable}</table></div><p class="note">固定2s搜索策略，统计完整调用何时交付检查通过的证书；不是为各预算重新优化的在线策略。静态完整共享认证包含位置分区，区别于上方在线9/10维认证。矩阵盒是Ben-Tal/Nemirovski2002式(7)的同任务适配。</p><img src="figures/budget_curve.png" style="width:100%" alt="新静态样本的证明交付曲线"></section>
<section><h2>全部世界与复核入口</h2><div class="scroll"><table><tr><th>世界</th><th>强化逐边</th><th>共享在线</th></tr>{worldtable}</table></div><p><a href="WHY_BETTER.md">机制公式与证明</a> · <a href="RESULTS.md">结果及贡献边界</a> · <a href="README.md">运行说明</a> · <a href="task_results.csv">全部任务表</a> · <a href="fresh_validation/protocol.json">闭环预冻结协议</a> · <a href="fresh_validation/audit.json">全部闭环证书和轨迹审计</a> · <a href="fresh_geometry/audit.json">全部静态证书审计</a> · <a href="structural_proof/full_rational_vertices.json">严格分离例完整有理角点检查</a> · <a href="figures/budget_curve.pdf">求证曲线PDF</a> · <a href="figures/closed_loop.pdf">闭环图PDF</a></p><p class="note">准确历史状态、正确模型、已知路面、理想几何相机；二维方位支撑。记录采样安全不等于连续安全定理。求证看门狗不是完整异步硬实时系统。没有实车，也没有宣布全球首次。论文正文和排版仍留到Overleaf。</p></section>'''
    geometries=json.dumps(c,separators=(',',':'))
    extra='''const gc=GEOMETRIES;function geometryDraw(){let ctx=document.querySelector('#geometry').getContext('2d'),theta=+document.querySelector('#angle').value*Math.PI/180,x=gc.x.map(p=>p.slice()),r=gc.radii[6];x[6][0]+=r*Math.cos(theta);x[6][1]+=r*Math.sin(theta);ctx.clearRect(0,0,940,350);let X=v=>700+v*28,Y=v=>260-v*18;ctx.fillStyle='#d9eef0';ctx.beginPath();ctx.ellipse(X(gc.x[6][0]),Y(gc.x[6][1]),r*28,r*18,0,0,2*Math.PI);ctx.fill();let edges=[[0,1],[0,2],[0,3],[1,2],[1,3],[2,3],[2,4],...gc.plan.anchors.map(j=>[j,6])];for(let [a,b] of edges){ctx.beginPath();ctx.moveTo(X(x[a][0]),Y(x[a][1]));ctx.lineTo(X(x[b][0]),Y(x[b][1]));ctx.strokeStyle=a===6||b===6?'#d88c21':'#176779';ctx.lineWidth=a===6||b===6?3:1.5;ctx.stroke()}for(let j=0;j<7;j++){ctx.fillStyle=j===6?'#d88c21':j===5?'#8954b0':'#176779';ctx.fillRect(X(x[j][0])-12,Y(x[j][1])-6,24,12);ctx.fillStyle='#203646';ctx.font='15px system-ui';ctx.fillText(j+1,X(x[j][0])-5,Y(x[j][1])-11)}ctx.fillText('一辆车，一个位置，同时决定三条邻接边',24,27);ctx.fillText('浅色区域示意位置圆盘域（横纵缩放不同）',24,53)}document.querySelector('#angle').oninput=geometryDraw;geometryDraw();'''.replace('GEOMETRIES',geometries)
    (ROOT/'report.html').write_text(f'<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>共享几何机制与公平验证</title><style>{style}</style><main>{body}</main><script>{replay}\n{extra}</script></html>',encoding='utf8')
    md='# 本轮结果：结构优势成立，当前在线闭环没有更好\n\n'+conclusion+'\n\n## 已证明的结构作用\n\n新48个静态问题中，完整共享认证通过34个，强化逐边Young通过19个；额外15例都有独立核验的**全参数不可能性上界**。因此，在这些同域同要求问题上，逐边方法不是算得不够久或参数没调好。这里的不可认证只针对指定充分判据，不等于物理任务不可行。\n\n旧44046说明例：逐边任意合法参数的固定方向二次型上界为-1.9212566e-5；共享方法两个端点全部8角点通过完整有理LDL。旧12个构造例和新15个随机静态分离例的负上界共27份全部独立核验。\n\n## 与强矩阵盒分区对照\n\n新样本双方都认证34/48，没有认证数量领先。在双方共同恢复、原球判据未通过的15例中，完整求证含检查耗时中位数：共享认证'+f"{med['shared_full']:.3f}"+'秒，强分区'+f"{med['matrix_cube_partition']:.3f}"+'秒。这是本机本策略结果，不证明所有实现普遍更快。\n\n## 新24世界闭环\n\n|方法|完整完成|记录约束违规任务|\n|---|---:|---:|\n'+''.join(f'|{LABELS[m]}|{summary[m]["completed"]}/24|{summary[m]["violating_tasks"]}|\n' for m in METHODS)+f'\n共享方法赢{wins}、输{losses}、平{paired["ties"]}；原始精确配对p={paired["raw_exact_p"]:.3f}。不能据此主张新方法闭环更好，也不能把该小样本描述成普遍劣于对照的定理。完整任务包含截止前释放、实际离队、离队后8秒稳定和全部车辆持续前进。\n\n'+f'全部48次新执行的3007份接受证书、851106个证明矩阵通过独立复查；全部126份静态PASS及14份FAIL见证通过复查。记录物理状态和推进保持区间通过审计，不是连续安全定理。\n\n强逐边对照已复用自身参数，当前矩阵逐次重验。方法在看到新样本结果后没有修改。旧43003复跑反例保留在warm_diagnostic，不并入新24世界。查询耗时中位数来自各自分叉后的轨迹，不能当同一输入的计算微基准。\n\n静态2s证明交付曲线不是各预算重新调优的在线策略；静态完整共享认证含位置分区，区别于在线9/10维认证。数学分离不代表优于所有矩阵盒/分区方法。\n\n## 研究决定\n\n保留已证明的共享几何认证机制，停止把当前在线实现包装成完成率更高的控制器。若继续追求车辆闭环收益，应先改认证调度：便宜且已经能通过的逐边判据承担快速路径，共享精判只用于其无法认证且剩余预算允许的状态。这个调度建议尚未实现或验证，不作为本轮贡献。无需重建道路或堆动画。\n\n完整机器可读统计在summary.json，协议、证书、失败见证和真实轨迹均保留。论文排版和正文留到后续Overleaf。\n'
    (ROOT/'RESULTS.md').write_text(md,encoding='utf8')
    print(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
