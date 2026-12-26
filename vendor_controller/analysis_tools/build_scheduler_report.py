import sys,json,re,csv
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT,save
from scipy.stats import binomtest

MODES=['box_warm','portfolio'];LABELS={'box_warm':'强化逐边对照','portfolio':'基础判据优先＋按预算共享精判','hybrid':'旧共享在线版本（诊断）'}
def main():
    base=ROOT/'fresh_validation';data=json.loads((base/'aggregate.json').read_text('utf8'));assert data['complete'];audit=json.loads((base/'audit.json').read_text('utf8'));assert audit['complete']
    rows=data['results'];by={(r['seed'],r['mode']):r for r in rows};seeds=sorted({r['seed'] for r in rows});summary={}
    for mode in MODES:
        rs=[by[s,mode] for s in seeds];qs=[q for s in seeds for q in json.loads((base/str(s)/mode/'gate_queries.json').read_text('utf8'))]
        summary[mode]=dict(tasks=len(seeds),completed=sum(r['success'] for r in rs),violating_tasks=sum(any(r['violations'].values()) for r in rs),queries=len(qs),accepted=sum(q['certified'] for q in qs),overruns=sum(q['overrun'] for q in qs),median_query_ms=float(np.median([q['wall_s'] for q in qs]))*1000,
            shared_attempt_queries=sum(any(z['action']=='attempt' for z in (q.get('scheduler') or {}).get('stages',[])) for q in qs),
            accepted_shared_recoveries=sum(q['certified'] and (q.get('scheduler') or {}).get('route')=='shared_recovery' for q in qs),
            shared_proofs_found=sum((q.get('scheduler') or {}).get('route')=='shared_recovery' for q in qs),
            budget_skipped_stages=sum(z['action']=='skip_budget' for q in qs for z in (q.get('scheduler') or {}).get('stages',[])))
        stages=[z for q in qs for z in (q.get('scheduler') or {}).get('stages',[])]
        summary[mode]['stages']={str(d):dict(attempts=sum(z['dims']==d and z['action']=='attempt' for z in stages),skipped=sum(z['dims']==d and z['action']=='skip_budget' for z in stages),proofs=sum(z['dims']==d and z['action']=='attempt' and z['certified'] for z in stages),median_attempt_ms=float(np.median([z['wall_s'] for z in stages if z['dims']==d and z['action']=='attempt']))*1000 if any(z['dims']==d and z['action']=='attempt' for z in stages) else None) for d in [6,9,10]}
    wins=sum(by[s,'portfolio']['success'] and not by[s,'box_warm']['success'] for s in seeds);losses=sum(by[s,'box_warm']['success'] and not by[s,'portfolio']['success'] for s in seeds)
    paired=dict(wins=wins,losses=losses,ties=len(seeds)-wins-losses,raw_exact_p=float(binomtest(wins,wins+losses,.5).pvalue) if wins+losses else 1.)
    diag=json.loads((ROOT/'development_diagnostic/aggregate.json').read_text('utf8'));assert diag['complete'];da=json.loads((ROOT/'development_diagnostic/audit.json').read_text('utf8'));assert da['complete']
    windows=json.loads((ROOT/'geometry_windows/results.json').read_text('utf8'));assert windows['complete']
    diagnosis=json.loads((ROOT/'unknown_diagnosis.json').read_text('utf8'));assert diagnosis['complete']
    diagnosis_text=f"失败任务中按固定的事后抽样规则抽取{diagnosis['samples']}个截止前未知查询，其中{diagnosis['samples_with_affine_center_obstruction']}个在至少一个交接端点存在精确负二次型，阻止当前全域Taylor下界通过；{diagnosis['samples_with_declared_center_counterexample']}个在声明位置盒的中心存在真实几何反例。前者说明只增加同一下界的枚举维度不能解决这些查询；后者也不能证明该中心位置在车辆动力学下可达。没有查询的失败世界没有进入这一诊断。"
    stage_table=''.join(f'<tr><td>{d}</td><td>{v["attempts"]}</td><td>{v["skipped"]}</td><td>{v["proofs"]}</td><td>{round(v["median_attempt_ms"],3) if v["median_attempt_ms"] is not None else "—"}</td></tr>' for d,v in summary['portfolio']['stages'].items())
    window_table=''.join(f'<tr><td>{name}</td><td>{sum(q["base_certified"] for q in windows["rows"] if q["fixture"]==name)}/5</td><td>{sum(q["accepted"] for q in windows["rows"] if q["fixture"]==name)}/5</td><td>{min(q["total_wall_s"] for q in windows["rows"] if q["fixture"]==name)*1000:.2f}–{max(q["total_wall_s"] for q in windows["rows"] if q["fixture"]==name)*1000:.2f}ms</td></tr>' for name in ['strict_shared','cheap_pass'])
    out=dict(complete=True,methods=summary,paired=paired,diagnostic=[dict(method=r['mode'],completed=r['success'],release_s=r['release_time']) for r in diag['results']],geometry_windows=windows['rows'],unknown_diagnosis={k:v for k,v in diagnosis.items() if k!='rows'},audit=dict(accepted_proofs=audit['accepted_proofs'],checked_matrices=audit['independently_checked_matrices']))
    save(ROOT/'summary.json',out)
    dep={(r['seed'],r['mode']):r['departure'] for r in audit['rows']}
    with (ROOT/'task_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['seed','family','method','success','release_s','physical_departure_s','settled_after_departure_s','queries','overruns']);writer.writeheader()
        for r in rows:writer.writerow(dict(seed=r['seed'],family=r['family'],method=r['mode'],success=r['success'],release_s=r['release_time'],**dep[r['seed'],r['mode']],queries=r['queries'],overruns=r['budget_overruns']))
    def export(s,phase,methods):
        world=dict(seed=s,methods={})
        for mode in methods:
            f=ROOT/phase/str(s)/mode;sc=json.loads((f/'scenario.json').read_text('utf8'));r=json.loads((f/'summary.json').read_text('utf8'))
            with np.load(f/'trajectory.npz') as z:
                take=np.arange(0,len(z['time']),2);d={k:np.round(z[k][take],5).tolist() for k in ['time','state','weights','alpha','support','power','wheel_angles','height','camera','camera_axis']}
            d.update(scenario=sc,summary=r);world['methods'][mode]=d
        p=ROOT/'data'/f'{s}.js';p.parent.mkdir(exist_ok=True);p.write_text('window.WORLD='+json.dumps(world,ensure_ascii=False,separators=(',',':'))+';',encoding='utf8')
    for s in seeds:export(s,'fresh_validation',MODES)
    ds=diag['results'][0]['seed'];export(ds,'development_diagnostic',['box_warm','portfolio','hybrid'])
    template=(ROOT/'analysis_tools/report_template.html').read_text('utf8');style=re.search(r'<style>(.*?)</style>',template,re.S)[1]
    script=re.search(r'<script>(.*?)</script>',template,re.S)[1].replace('const MODES=@@METHODS@@','let MODES='+json.dumps(MODES)).replace('@@SEED@@',str(ds)).replace('WORLD.methods.hybrid','WORLD.methods.portfolio')
    script=script.replace('replay.ready=true;replay.world=WORLD;setFrame(frame)','MODES=Object.keys(WORLD.methods);document.querySelector("#legacy").style.display=WORLD.methods.hybrid?"block":"none";replay.ready=true;replay.world=WORLD;setFrame(frame)')
    cards=''.join(f'<article {"id=legacy" if m=="hybrid" else ""}><h3>{LABELS[m]}</h3><canvas id="scene_{m}" width="940" height="480"></canvas><canvas id="plot_{m}" width="940" height="110"></canvas><div id="metric_{m}" class="metrics"></div></article>' for m in MODES+['hybrid'])
    options=f'<option value="{ds}" selected>旧{ds} · 修复诊断，不计入新样本</option>'+''.join(f'<option value="{s}">新{s} · {by[s,"portfolio"]["family"]}</option>' for s in seeds)
    table=''.join(f'<tr><td>{LABELS[m]}</td><td>{summary[m]["completed"]}/24</td><td>{summary[m]["violating_tasks"]}</td><td>{summary[m]["overruns"]}</td><td>{summary[m]["accepted_shared_recoveries"]}</td></tr>' for m in MODES)
    diagtable=''.join(f'<tr><td>{LABELS[r["mode"]]}</td><td>{r["release_time"]}s</td><td>{"完成" if r["success"] else "未按期完成"}</td></tr>' for r in diag['results'])
    cases=''.join(f'<tr><td>{s}</td>'+''.join(f'<td>{"完成" if by[s,m]["success"] else "未完成"}；释放{by[s,m]["release_time"] if by[s,m]["release_time"] is not None else "—"}s</td>' for m in MODES)+'</tr>' for s in seeds)
    conclusion='新方法在本批次完成率持平，尚无相对强化对照的额外闭环收益。' if wins==losses else '本批次新方法'+('完成更多任务，仍需扩大独立验证。' if wins>losses else '完成更少任务，不能主张闭环优势。')
    body=f'''<header><span class="badge">24个全新世界×2方法 · 旧诊断单独统计</span><h1>便宜判据先通过，再按预算做共享精判</h1><p><b>{conclusion}</b></p><p>修正上一阶段的调用顺序。新方法先完整执行强化逐边基础路径，已有当前合法证明立即返回；无证书时，才根据剩余预算尝试共享6/9/10维认证。实际总耗时超100ms仍不允许推进。</p></header>
<section><h2>新24世界完整闭环</h2><table><tr><th>方法</th><th>完整完成</th><th>违规任务</th><th>总超预算调用</th><th>共享恢复接受</th></tr>{table}</table><p>配对：新方法赢{wins}、输{losses}、平{paired['ties']}；原始精确配对p={paired['raw_exact_p']:.4g}。共享搜索被调用{summary['portfolio']['shared_attempt_queries']}次，获得证书{summary['portfolio']['shared_proofs_found']}次，预算内接受{summary['portfolio']['accepted_shared_recoveries']}次。没有证书仍为未知，不能当作物理不可行。</p><p class="note">完成要求28s前释放、真实驶离、驶离后8s稳定和记录约束/全车推进通过。查询次数不当独立样本。各自轨迹上的耗时统计不等于同一输入微基准。</p></section>
<section><h2>旧47002修复诊断</h2><table><tr><th>方法</th><th>释放</th><th>完整任务</th></tr>{diagtable}</table><p class="note">旧任务新同机复跑，不并入24个新世界；修复相对旧共享实现的回归，不等于领先强对照。默认三方法同步回放该诊断，选择新世界则显示两种冻结方法。</p></section>
<section><h2>真实车辆同步回放</h2><div class="controls"><select id="world">{options}</select><button id="play" class="primary">播放</button><button id="reset">回到开始</button><button id="handoff">看接近交接</button><button id="depart">看真实驶离</button><select id="speed"><option value="1">1×</option><option value="2" selected>2×</option><option value="4">4×</option></select><b id="clock"></b><label><input id="trails" type="checkbox" checked>实际轨迹</label><label><input id="fov" type="checkbox">相机视锥</label></div><input id="scrub" type="range" min="0" max="325" step="1" value="125"><p id="condition" class="note"></p><div class="cards">{cards}</div><p class="note">紫色是实际离队车6，金色是替补，蓝色为保留成员，绿色/灰色是实际独立运行车辆。前轮角、路面、拓扑与轨迹来自保存的车辆状态。</p></section>
<section><h2>已知几何上的调度API检查</h2><p>两个已知说明性几何各重复5次，检查便宜通过与共享恢复路径。严格分离例的基础判据不能认证；新API仍可以尝试保留共享关系的当前证明。具体总耗时和是否预算内接受在 <a href="geometry_windows/results.json">完整窗口记录</a>。不是新增随机静态样本，也不是物理车辆实验，计时不包含物理包络和公共球判据。</p></section>
<section><h2>全部任务与复核</h2><div class="scroll"><table><tr><th>新世界</th><th>强化逐边</th><th>调度版</th></tr>{cases}</table></div><p><a href="RESULTS.md">最终结果</a> · <a href="README.md">原理与运行</a> · <a href="THEORY_SCHEDULER.md">调度正确性和保证范围</a> · <a href="task_results.csv">全部任务CSV</a> · <a href="fresh_validation/protocol.json">预冻结协议与源码</a> · <a href="fresh_validation/audit.json">全部证书、轨迹和真实驶离审计</a> · <a href="figures/scheduler.pdf">研究图PDF</a></p><p class="note">成本预测不能证明按时完成；最终实际耗时看门狗才决定接受。准确历史状态、正确模型、已知地形、理想几何感知、二维方位支撑。记录采样安全不等于连续安全定理。固定仿真时钟，不模拟全部操作系统/异步硬实时调度。不宣布全球首次，论文正文与排版留到Overleaf。</p></section>'''
    body+=f'<section><h2>共享搜索的实际调度</h2><table><tr><th>枚举维数</th><th>实际尝试</th><th>预算预测跳过</th><th>找到证书</th><th>单阶段耗时中位数/ms</th></tr>{stage_table}</table><p class="note">阶段耗时不包含此前基础路径和物理包络；阶段调用不是独立任务样本。</p></section><section><h2>困难任务为什么仍未通过</h2><p>{diagnosis_text}</p><p><a href="unknown_diagnosis.json">完整负二次型、向量和端点记录</a></p><p class="note">这是事后确定性抽样，不代表所有查询的发生比例。认证器未知不等于任务不可行；这些证据用于区分证明表达式的保守性和声明误差域过大。</p></section>'
    body=body.replace('<h2>已知几何上的调度API检查</h2>',f'<h2>已知几何上的调度API检查</h2><table><tr><th>已知几何</th><th>逐边通过</th><th>调度API预算内通过</th><th>API总耗时范围</th></tr>{window_table}</table>')
    (ROOT/'report.html').write_text(f'<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>认证调度与闭环验证</title><style>{style}</style><main>{body}</main><script>{script}</script></html>',encoding='utf8')
    md='# 调度修正与新闭环结果\n\n'+conclusion+'\n\n|方法|完整完成|违规任务|共享预算内恢复|\n|---|---:|---:|---:|\n'+''.join(f'|{LABELS[m]}|{summary[m]["completed"]}/24|{summary[m]["violating_tasks"]}|{summary[m]["accepted_shared_recoveries"]}|\n' for m in MODES)+f'\n新方法赢{wins}、输{losses}、平{paired["ties"]}；原始配对p={paired["raw_exact_p"]:.4g}。\n\n共享搜索调用{summary["portfolio"]["shared_attempt_queries"]}次，获得证书{summary["portfolio"]["shared_proofs_found"]}次，预算内接受{summary["portfolio"]["accepted_shared_recoveries"]}次。若恢复未改变任务，不宣称额外闭环收益。\n\n旧47002单例诊断与两个已知几何API窗口单独统计，不并入新24世界。通过预测余量允许开始计算，不能替代实际时长看门狗；也没有证明实时预算下接受集合必然包含对照。每个完成任务都通过真实驶离后8s稳定的附加审计。\n\n此阶段是在保持研究主线的前提下修复不必要的计算回归，不把普通级联调用宣布成独立学术创新。后续重点应检查新增共享证书能改变决策的真实几何/误差条件，不能单凭与基础对照持平宣布车辆收益。完整证据和局限保留。\n'
    md+='\n## 困难任务诊断\n\n'+diagnosis_text+'\n\n这是事后确定性抽样，不代表所有查询的发生比例；并非任务不可行证明。原始负二次型及精确向量在unknown_diagnosis.json。\n'
    (ROOT/'RESULTS.md').write_text(md,encoding='utf8');print(json.dumps(out,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()

