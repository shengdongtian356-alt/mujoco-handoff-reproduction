"""Independent elementary exact test on the complete registered primary batch."""
from pathlib import Path
import json,math
from fractions import Fraction
ROOT=Path(__file__).resolve().parents[1]

def main():
    data=json.loads((ROOT/'loaded_validation/aggregate.json').read_text('utf8'))
    assert data['complete'] and len(data['results'])==288
    by={(r['seed'],r['mode']):r['success'] for r in data['results']}
    seeds=sorted({s for s,m in by});assert len(seeds)==96;rows=[]
    for method in ['role_edge','role_taylor']:
        wins=sum(by[s,'role_minorant'] and not by[s,method] for s in seeds)
        losses=sum(by[s,method] and not by[s,'role_minorant'] for s in seeds);n=wins+losses
        p=min(Fraction(1),Fraction(2*sum(math.comb(n,k) for k in range(min(wins,losses)+1)),2**n)) if n else Fraction(1)
        rows.append(dict(baseline=method,wins=wins,losses=losses,exact_fraction=str(p),raw_p=float(p),
            net_completed=wins-losses,absolute_rate_difference=(wins-losses)/len(seeds)))
    adjusted=0.
    for i,row in enumerate(sorted(rows,key=lambda r:r['raw_p'])):
        adjusted=max(adjusted,min(1.,(2-i)*row['raw_p']));row['holm_adjusted_p']=adjusted
    summary=json.loads((ROOT/'confirmation_summary.json').read_text('utf8'));assert summary['complete']
    original={r['baseline']:r for r in summary['loaded']['paired']}
    for row in rows:
        other=original[row['baseline']]
        for key in ['wins','losses']:assert row[key]==other[key]
        assert abs(row['raw_p']-other['raw_exact_p'])<1e-15
        assert abs(row['holm_adjusted_p']-other['holm_adjusted_p'])<1e-15
    result=dict(valid=True,worlds=96,rows=rows,
        scope='Independent elementary binomial-coefficient calculation on the COMPLETE fixed primary batch, checked against SciPy analysis; no early stopping, added comparisons, or pooled regression worlds.')
    (ROOT/'statistical_crosscheck.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('INDEPENDENT EXACT STATISTICS PASS',flush=True)

if __name__=='__main__':main()
