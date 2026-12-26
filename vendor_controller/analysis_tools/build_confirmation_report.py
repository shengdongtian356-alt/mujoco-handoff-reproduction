import sys,json,re,html
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import ROOT
METHODS=['role_edge','role_taylor','role_minorant']
LABELS={'role_edge':'强化逐边准入','role_taylor':'强化共享Taylor准入','role_minorant':'互补共享几何准入'}
def read(p):return json.loads(p.read_text('utf8'))
def main():
    result=read(ROOT/'confirmation_summary.json');assert result['complete'];witness=read(ROOT/'mechanism_witnesses.json')
    conclusion='本批次确认了新增闭环优势。' if result['advantage_confirmed'] else '本批次尚未达到预设的闭环优势确认标准。'
    opts=[];tables=[]
    for phase,label in [('loaded_validation','重载确认'),('mixed_validation','混合回归')]:
        rs=read(ROOT/phase/'aggregate.json')['results'];seeds=sorted({r['seed'] for r in rs});by={(r['seed'],r['mode']):r for r in rs}
        cases=''
        for seed in seeds:
            world=dict(seed=seed,phase=phase,methods={})
            for mode in METHODS:
                folder=ROOT/phase/str(seed)/mode;sc=read(folder/'scenario.json');summary=read(folder/'summary.json')
                with np.load(folder/'trajectory.npz') as z:
                    take=np.arange(0,len(z['time']),2)
                    d={k:np.round(z[k][take],5).tolist() for k in ['time','state','weights','alpha','support','power','wheel_angles','height','camera','camera_axis']}
                # Request and actual execution are displayed separately.
                logs=read(folder/'transfer_filter.json');entries=sorted([q for q in logs if q.get('type') not in ['commit_revalidation','commit_noop']],key=lambda q:q['time']);n=0;desired=0.;requested=[]
                for t in d['time']:
                    while n<len(entries) and entries[n]['time']<=t+1e-7:
                        q=entries[n];base=float(q['case']['ends'][0]) if 'case' in q else desired
                        desired=min(1.,base+float(q.get('rate',0))*sc['settings']['control_dt']);n+=1
                    requested.append(round(desired,5))
                commits=sorted([q for q in logs if q.get('type')=='commit_revalidation'],key=lambda q:q['time']);ci=0;last=None;commit=[]
                for t in d['time']:
                    while ci<len(commits) and commits[ci]['time']<=t+1e-7:
                        q=commits[ci];last=dict(time=q['time'],accepted=bool(q.get('certified')),wall_ms=round(1000*q.get('wall_s',0),2),shared=bool(q.get('recovered_root')),reason=q.get('reason'),applied=q.get('applied'),proof_model=next((z.get('model','independent_edge') for z in reversed(q.get('role_trace') or []) if z.get('certified')),None));ci+=1
                    commit.append(last)
                d.update(scenario=sc,summary=summary,requested=requested,last_commit=commit);world['methods'][mode]=d
            points=np.concatenate([np.asarray(d['state'])[:,:,:2].reshape(-1,2) for d in world['methods'].values()]);low=points.min(axis=0)-[8.,6.];high=points.max(axis=0)+[8.,6.]
            world['view']=dict(xmin=float(low[0]),xmax=float(high[0]),ymin=float(low[1]),ymax=float(high[1]))
            data=ROOT/'data';data.mkdir(exist_ok=True);(data/f'{seed}.js').write_text('window.WORLD='+json.dumps(world,ensure_ascii=False,separators=(',',':'))+';',encoding='utf8')
            opts.append(f'<option value="{seed}" {"selected" if seed==result["representative_seed"] else ""}>{label} {seed} · {by[seed,METHODS[0]]["family"]}</option>')
            cases+='<tr><td>'+str(seed)+'</td>'+''.join('<td>'+('完成' if by[seed,m]['success'] else '未完成')+'；释放 '+('—' if by[seed,m]['release_time'] is None else str(by[seed,m]['release_time'])+'s')+'</td>' for m in METHODS)+'</tr>'
        tables.append(f'<details><summary>{label}全部{len(seeds)}个世界，含所有失败</summary><div class="scroll"><table><tr><th>种子</th>'+''.join(f'<th>{LABELS[m]}</th>' for m in METHODS)+f'</tr>{cases}</table></div></details>')
    def cohort(key,title):
        s=result[key];table=''.join(f'<tr><td>{LABELS[m]}</td><td>{s["methods"][m]["completed"]}/{s["worlds"]}</td><td>{s["methods"][m]["violating_tasks"]}</td><td>{s["methods"][m]["shared_advancing_commits"]}</td><td>{s["methods"][m]["late_queries"]}</td><td>{s["methods"][m]["median_query_ms"]:.2f}</td></tr>' for m in METHODS)
        paired=''.join(f'<li>对{LABELS[q["baseline"]]}：赢{q["wins"]}、输{q["losses"]}、平{q["ties"]}；双侧配对精确p={q["raw_exact_p"]:.5g}；Holm校正p={q["holm_adjusted_p"]:.5g}。</li>' for q in s['paired']) if key=='loaded' else '<li>混合任务单独作为回归检查，不并入主要统计检验。</li>'
        failures=''.join(f'<li>{LABELS[m]}：未释放{s["methods"][m]["no_release_tasks"]}例，超时释放{s["methods"][m]["late_release_tasks"]}例，未选出共同候选{s["methods"][m]["no_common_candidate_tasks"]}例；名义规划任务承诺未实现{s["methods"][m]["nominal_promise_false_accept_tasks"]}例。</li>' for m in METHODS)
        return f'<section><h2>{title}</h2><div class="scroll"><table><tr><th>方法</th><th>完整完成</th><th>违规任务</th><th>共享证书实际推进次数</th><th>超预算查询</th><th>查询中位毫秒</th></tr>{table}</table></div><ul>{paired}</ul><p>独立复查{s["audit"]["accepted_proofs"]}份接受证明、{s["audit"]["checked_matrices"]}个矩阵检查。完成任务均复核真实离队及离队后8秒稳定。</p><details><summary>失败类型与名义承诺</summary><ul>{failures}</ul><p class="note">“名义任务承诺未实现”是上游规划器的截止/任务指标；不等于一个错误的几何PASS。几何证书仅认证支撑，不把其包装为任务必定完成的保证。</p></details><p class="note">统计单位是完整世界，不把重复查询当独立样本。耗时是各自闭环轨迹上的运行成本，不是同输入速度排名。96个任务固定完成后才判断优势。</p></section>'
    regime_rows=''.join('<tr><td>'+str(z['delay_s'])+'</td><td>'+str(z['support_floor'])+'</td><td>'+str(z['worlds'])+'</td>'+''.join('<td>'+str(z['completed'][m])+'</td>' for m in METHODS)+'</tr>' for z in result['loaded']['regimes'])
    regimes='<details><summary>按事前固定的通信迟延／支撑要求查看完成数</summary><div class="scroll"><table><tr><th>迟延s</th><th>支撑要求</th><th>世界数</th>'+''.join('<th>'+LABELS[m]+'</th>' for m in METHODS)+'</tr>'+regime_rows+'</table></div><p class="note">分组仅描述作用条件，没有追加分组显著性检验。</p></details>'
    template=(ROOT/'analysis_tools/report_template.html').read_text('utf8');style=re.search(r'<style>(.*?)</style>',template,re.S)[1]
    style+=' .cards{grid-template-columns:repeat(3,minmax(0,1fr))}@media(max-width:1050px){.cards{grid-template-columns:1fr}}'
    script=re.search(r'<script>(.*?)</script>',template,re.S)[1].replace('@@METHODS@@',json.dumps(METHODS)).replace('@@SEED@@',str(result['representative_seed'])).replace('WORLD.methods.hybrid','WORLD.methods.role_minorant')
    changes={
        'const sx=7.0,ox=35,oy=235;const X=x=>ox+(x-8)*sx,Y=y=>oy-y*sx;':'const view=WORLD.view,sx=Math.min((W-70)/(view.xmax-view.xmin),(H-80)/(view.ymax-view.ymin));const X=x=>35+(x-view.xmin)*sx,Y=y=>H/2-(y-(view.ymin+view.ymax)/2)*sx;',
        'for(let x=8;x<135;x+=3)for(let y=-27;y<27;y+=3)':'for(let x=Math.floor(view.xmin/3)*3;x<view.xmax;x+=3)for(let y=Math.floor(view.ymin/3)*3;y<view.ymax;y+=3)',
        'for(let x=10;x<=130;x+=10)':'for(let x=Math.ceil(view.xmin/10)*10;x<=view.xmax;x+=10)',
        'for(let y=-20;y<=20;y+=10)':'for(let y=Math.ceil(view.ymin/10)*10;y<=view.ymax;y+=10)',
        'Math.max(8,v[0]-range)':'Math.max(view.xmin,v[0]-range)',
        'Math.min(135,v[0]+range)':'Math.min(view.xmax,v[0]+range)',
        'Math.max(-27,v[1]-range)':'Math.max(view.ymin,v[1]-range)',
        'Math.min(27,v[1]+range)':'Math.min(view.ymax,v[1]+range)',
        'let x=8+n,z=height(x,0,sc.terrain)':'let x=view.xmin+n*(view.xmax-view.xmin)/124,z=height(x,0,sc.terrain)'
    }
    for before,after in changes.items():
        assert before in script,before
        script=script.replace(before,after)
    script=script.replace("let departed=", "let departed=")
    script=script.replace("'<b>'+phase+'</b> · 新连接权重 '+d.alpha[i].toFixed(3)","'<b>'+phase+'</b> · 实际新权重 '+d.alpha[i].toFixed(3)+'；当前申请 '+d.requested[i].toFixed(3)")
    script=script.replace("['alpha','support']","['alpha','requested','support']").replace("key==='alpha'?66:700","key==='support'?700:66").replace("key==='alpha'?'#d88c21':'#176779'","key==='alpha'?'#d88c21':key==='requested'?'#a287b8':'#176779'")
    script=script.replace('橙：新权重 α　蓝：实际支撑 μ　红虚线：截止','橙：实际α　紫：申请α　蓝：支撑μ　红：截止')
    script+="\ndocument.querySelector('#focus').onchange=e=>{let single=e.target.value;document.querySelectorAll('.cards article').forEach(a=>a.hidden=single!=='all'&&a.dataset.mode!==single);document.querySelector('.cards').style.gridTemplateColumns=single==='all'?'':'1fr';draw()};\n"
    script=script.replace("plot(mode,i)}","let ticket=d.last_commit[i];if(ticket){document.querySelector('#metric_'+mode).innerHTML+='<br>最近执行复核 '+ticket.time.toFixed(1)+'s：'+(ticket.accepted?'允许推进':'保持当前连接')+'；'+(ticket.proof_model==='directional_minorant'?'方向共享证明':ticket.proof_model==='taylor'?'Taylor共享证明':ticket.proof_model==='independent_edge'?'逐边证明':'未获证明')+'；求证 '+ticket.wall_ms+'ms'}plot(mode,i)}")
    cards=''.join(f'<article data-mode="{m}"><h3>{LABELS[m]}</h3><canvas id="scene_{m}" width="940" height="480"></canvas><canvas id="plot_{m}" width="940" height="110"></canvas><div id="metric_{m}" class="metrics"></div></article>' for m in METHODS)
    negative=[q for q in witness['rows'] if q['obstruction']['all_eta_impossible']]
    mechanism=f'在{len(witness["rows"])}个获益世界的首个共享实际推进状态中，{len(negative)}个具有同证明子图的严格全参数逐边阻碍。' if witness['rows'] else '本批次未产生可供这项机制检查使用的获益世界。'
    usage=read(ROOT/'model_use_audit.json');assert usage['complete']
    nd=usage['actual_advancement_totals']['loaded_validation']['role_minorant'].get('directional_minorant',0)
    use=f'新增方向证明在主要批次实际授权{nd}次权重推进；{usage["winning_primary_worlds"]}个获益世界中，{usage["winning_primary_worlds_using_directional"]}个确实用到了它。这里排除了超时证明、仅申请、重复命令和未增加权重的复核。使用次数本身不替代完整任务比较和同输入证据。'
    extra=read(ROOT/'strong_same_input.json');nr=len(extra['rows']);neg=sum(z['taylor_center']['any_negative'] for z in extra['rows']);sdp=sum(z['matrix_cube']['within_total_2s'] for z in extra['rows']);part=sum(z['partition']['within_total_2s'] for z in extra['rows'])
    strong=f'另外对{nr}个获益状态作同输入反查：{neg}个有精确Taylor中心负二次型；2秒强矩阵盒SDP认证{sdp}个，2秒共享位置分区认证{part}个。后两者使用已有位置盒并排除预编译时间，只有实际求证总耗时不超过2秒才计入时限内通过；它们也有不同的非线性前端，因此不把本轮100ms闭环结果外推为战胜所有强验证工具。'
    structural=read(ROOT/'final_rigidity_audit.json');assert structural['complete']
    released=[z for z in structural['rows'] if z['samples_after_release']]
    missing=sum(not z['terminal'] for z in released)
    structure=f'另对{len(released)}次已释放执行复查完整六车网络：50ms记录中的实际终端刚性失败{structural["actual_rank_failures"]}例；接受的最终推进位置盒中，替补局部秩证明失败{structural["terminal_box_rank_failures"]}例，缺失最终推进证明{missing}例。局部秩与已复查的保留成员Schur支撑共同支持最终六车网络的接入；不把它推广为中间七车网络全程刚性或连续时间安全保证。'
    body=f'''<header><span class="badge">冻结96个全新重载世界 × 3方法；另12个混合回归世界</span><h1>共享位置认证是否产生实际交接收益？</h1><p><b>{conclusion}</b></p><p>12辆车采用相同的前轮转向四轮模型：6辆原车队、4辆可选替补、2辆独立交通车；多候选共同规划，替补接近、真实拓扑交接、旧成员驶离。只有准入认证路径不同。录像来自车辆实际积分状态。</p><p class="note">验收口径：28秒内替补就绪并解除旧成员连接；随后必须实际驶离车队、并通过离队后8秒稳定检查，整次物理记录持续到65秒。解除连接时刻与物理驶离时刻分开记录。</p></header>
    {cohort('loaded','主要确认：96个重载、迟延通信任务')}{regimes}{cohort('mixed','独立回归：12个一般／障碍／重载任务')}
    <section><h2>为什么这次可以改变决策</h2><p>{strong}</p><p>物理层先用合法驱动力和转向输入形成可达位置外包络；三方法使用完全相同的包络。几何层保留同一辆车在所有边中共享的位置误差，新下界只在中心投影方向扣除二次损失，避免均匀扣除过多支撑。证明还允许使用有保证的旧队或新队子图；这一选项也开放给所有对照。</p><p>{use} {mechanism}这是对指定逐边判据族的严格否证，不是对其他所有方法的否证。<a href="mechanism_witnesses.json">相同位置域、证明和精确负二次型</a>。</p><p>能申请推进不等于已经推进。接收执行时重新认证，最终超过100ms的证明一律不允许推进；回放分别显示申请权重和实际权重。</p><p class="note">本轮对照是优化后的逐边适配与原共享Taylor适配，不冒充所有已有论文的完整最优控制器。方向下界、共享变量、角色子图三者作用不能仅凭整条管线一次对照分别归因；本轮证明的是保留Taylor路径后新增的方向几何认证路径在共同物理层和共同角色调度上的作用。</p></section>
    <section><h2>全部108个世界可同步回放</h2><div class="controls"><select id="world">{''.join(opts)}</select><button id="play" class="primary">播放</button><button id="reset">回到开始</button><button id="handoff">看交接</button><button id="depart">看真实驶离</button><select id="speed"><option value="1">1×</option><option value="2" selected>2×</option><option value="4">4×</option></select><b id="clock"></b><select id="focus"><option value="all">三方法并排</option><option value="role_minorant">放大新方法</option><option value="role_taylor">放大Taylor对照</option><option value="role_edge">放大逐边对照</option></select><label><input id="trails" type="checkbox" checked>实际轨迹</label><label><input id="fov" type="checkbox">相机视锥</label></div><input id="scrub" type="range" min="0" max="325" step="1" value="125"><p id="condition" class="note"></p><div class="cards">{cards}</div><p class="note">紫色车6离队，金色是实际所选替补，绿色是未选候选，灰色是交通车。实际执行拓扑没有因证明选用子图而删边。全部前轮角、车身、道路高程、驱动功率和权重均来自保存数据。二维俯视图＋真实道路高程剖面，不宣称完整三维方位刚性。</p></section>
    <section><h2>审计和复现材料</h2><p>{structure}</p><p><a href="figures/confirmation.pdf">完成率和配对结果PDF</a> · <a href="figures/paired_closed_loop.pdf">真实交接过程PDF</a> · <a href="RESULTS.md">结果及局限</a> · <a href="README.md">代码原理和运行方式</a> · <a href="THEOREM_MINORANT.md">可核查的数学推导</a> · <a href="SEARCH_UPDATE.md">本轮文献核查</a> · <a href="final_rigidity_audit.json">完整六车结构的终端复查</a> · <a href="strong_same_input.json">同输入强SDP及分区反查</a> · <a href="model_use_audit.json">新增证明的实际授权记录</a> · <a href="statistical_crosscheck.json">配对统计独立复算</a> · <a href="task_results.csv">全部任务CSV</a> · <a href="confirmation_summary.json">机器可读统计</a> · <a href="reachability_audit.json">384条对抗输入物理包络检查</a> · <a href="loaded_validation/protocol.json">96世界运行前冻结协议</a> · <a href="mixed_registration.json">混合任务事前登记</a> · <a href="loaded_validation/audit.json">全部主要证明和实际离队审计</a> · <a href="mixed_validation/audit.json">混合任务审计</a></p>{''.join(tables)}<p class="note">假设准确历史状态、正确车辆参数和已知地形，理想几何感知；不是像素识别、硬件实验或连续时间安全证明。50ms物理记录与100ms推进保持区间经检查，浮点可达包络尚非经过验证的区间ODE求解。仿真时钟固定，100ms看门狗测实际求证耗时，完整操作系统硬实时性未证明。不得外推所有通信延迟、车辆或算法。论文排版留到之后Overleaf。</p></section>'''
    (ROOT/'report.html').write_text(f'<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>共享几何闭环确认</title><style>{style}</style><main>{body}</main><script>{script}</script></html>',encoding='utf8')
    md='# 固定批次闭环确认\n\n'+conclusion+'\n\n完整任务：28秒内替补就绪并解除旧成员连接，之后实际驶离且离队后连续稳定8秒；记录至65秒。物理驶离不是解除连接时刻，也不要求二者同一时刻。\n\n'
    for key,title in [('loaded','主要96世界'),('mixed','独立12混合世界')]:
        d=result[key];md+='## '+title+'\n\n|方法|完成|违规任务|共享实际推进|\n|---|---:|---:|---:|\n'
        for m in METHODS:
            z=d['methods'][m];md+=f'|{LABELS[m]}|{z["completed"]}/{d["worlds"]}|{z["violating_tasks"]}|{z["shared_advancing_commits"]}|\n'
        if key=='loaded':
            for q in d['paired']:md+=f'\n对{LABELS[q["baseline"]]}：赢{q["wins"]}、输{q["losses"]}、平{q["ties"]}，双侧精确p={q["raw_exact_p"]:.8g}，Holm校正p={q["holm_adjusted_p"]:.8g}。\n'
        md+=f'\n独立检查{d["audit"]["accepted_proofs"]}份接受证明、{d["audit"]["checked_matrices"]}个矩阵；每个报告成功的任务均有真实离队后8s稳定。\n'
    md+='\n## 完整终端结构复查\n\n'+structure+'\n\n'
    md+='\n## 同输入强反查\n\n'+strong+'\n\n'
    md+='\n## 作用与范围\n\n'+use+'\n\n'+mechanism+'这是指定独立逐边族的同子图判据分离，不是所有其他算法不可能通过的证明。开发任务51012、61006和此前中止批次保留，不并入108个新世界。\n\n三方法使用相同物理域、角色子图、车辆驾驶、候选路径、信息条件、时限与实际100ms总预算。新增方向下界不保证在任意域上强于原Taylor；超预算和未知仍拒绝推进。当前经验结果仅针对冻结任务总体。没有硬件或连续安全保证，没有全球首次声明。正文留到Overleaf。\n'
    (ROOT/'RESULTS.md').write_text(md,encoding='utf8');print(conclusion,flush=True)
if __name__=='__main__':main()
