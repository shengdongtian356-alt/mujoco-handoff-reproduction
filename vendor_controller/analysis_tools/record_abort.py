import json,hashlib,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    base=ROOT/'loaded_validation';p=json.loads((base/'protocol.json').read_text('utf8'));a=json.loads((base/'aggregate.json').read_text('utf8'));assert not a['complete']
    for name,digest in p['sources'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    partial=[]
    complete={(r['seed'],r['mode']) for r in a['results']}
    for f in base.glob('*/role_*'):
        if not f.is_dir() or not f.parent.name.isdigit():continue
        if (int(f.parent.name),f.name) not in complete:partial.append(f.relative_to(ROOT).as_posix())
    record=dict(aborted=True,date_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),planned_worlds=48,completed_worlds=len(a['results'])//3,completed_executions=len(a['results']),partial_folders=partial,
        reason='Engineering failure: no additional completions, one observed reverse result, high proof cost and nonadvancing revalidation. Directional and Taylor bounds are complementary, but the directional arm did not retain the shared-Taylor route. Preserve all executed outcomes; validate faster common arithmetic and complementary routes in a NEW source tree and NEW seeds.',
        inference='Fixed-N confirmation was NOT completed. No confirmatory p-value, advantage assertion or planned48/12 success denominator may be reported. Raw aggregate.complete remains false. Completed15-world subset is developmental evidence only.',
        sources_unchanged=True,mixed_registration_cancelled_before_execution=True)
    (base/'aborted.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8')
    (ROOT/'ABORTED.md').write_text('# 本次固定确认中止，未确认优势\n\n'+f'原计划48个重载世界；完成{record["completed_worlds"]}个完整三方法世界、{record["completed_executions"]}次执行。未完成文件夹单独标记，不纳入可用任务。源码没有在运行中修改。\n\n'+'这批固定N确认没有完成，因此不计算或使用确认性显著性结论。已完成的全部成功与失败保留为开发证据，aggregate.complete仍为false。方向下界不能全面替代旧Taylor；实现的昂贵公共扫参与重复重验证使实际推进受限，需要先验证加速计算并保留互补路径，再在新工作区用全新种子冻结验证。\n\n原12个混合任务登记在执行前取消，没有把它们假称已运行。旧代码、协议和15世界结果不得覆盖。此目录内的快速数值原型尚未采用，原型测试不算闭环优势。\n',encoding='utf8')
    print(json.dumps(record,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
