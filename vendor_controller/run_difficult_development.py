from core import ROOT,save
from task_factory import task
from benefit_pilots import pair
rows=[]
for seed,delay,floor in [(51012,.8,.04),(61006,.85,.04)]:
    sc=task(seed,'heavy');sc['settings'].update(packet_delay=delay,packet_ttl=3.,radio_range=50.)
    sc.update(support_floor=floor,release_deadline=28.,certificate_budget_s=.1)
    rows+=pair(sc,ROOT/'difficult_development',['role_edge','role_taylor','role_minorant'])
    save(ROOT/'difficult_development/aggregate.json',dict(complete=False,results=rows))
save(ROOT/'difficult_development/aggregate.json',dict(complete=True,results=rows))
