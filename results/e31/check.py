"""Reconstruct integer counts from the three supplied notebook screenshots."""
from pathlib import Path
import csv
base=Path(__file__).parent
# Overall, both, copy, old, resident, both ordered, hit rates for 101/202/303
raw="""M1 32.67 3.33 80 15.83 58.89 5 11.67 6.67 10
M2 32.33 1.67 80 14.17 61.11 3.33 6.67 3.33 3.33
M5 35.67 1.67 86.67 20 62.22 3.33 11.67 8.33 13.33
M6 37.33 3.33 76.67 25.83 62.22 6.67 28.33 13.33 20
M7 33 3.33 80 15.83 60 5 11.67 6.67 10
M8 32.67 3.33 80 15.83 58.89 5 11.67 6.67 10
M9 33 3.33 80 16.67 58.89 5 11.67 6.67 10
M10 35 3.33 80 18.33 63.33 5 11.67 6.67 11.67
M11 32.33 1.67 80 15 60 3.33 5 6.67 8.33
M12 33 0 83.33 12.5 65.56 1.67 5 3.33 6.67
oracle 50.33 3.33 76.67 54.17 67.78 10 76.67 20 56.67
random 29 1.67 63.33 10 61.11 1.67 0 0 3.33
recent 30.67 1.67 63.33 11.67 64.44 1.67 0 0 0
never 30.67 1.67 63.33 11.67 64.44 1.67
full 47 5 86.67 45.83 63.33 15"""
def recover(p,n):
    k=round(float(p)*n/100)
    assert round(100*k/n,2)==float(p)
    return k
with (base/'comparison.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow('method correct_300 exact_pct old_120 resident_90 both_60 copy_30 both_ordered_words_60 evidence_180 evidence_pct hits101_60 hits202_60 hits303_60'.split())
    for line in raw.splitlines():
        tag,*v=line.split()
        c,b,i,o,r,ordered=map(recover,v[:6],[300,60,30,120,90,60])
        assert c==b+i+o+r and ordered>=b
        h=[recover(p,60) for p in v[6:]]
        assert len(h)==(0 if tag in ('full','never') else 3)
        ev=[sum(h),round(100*sum(h)/180,2),*h] if h else ['']*5
        w.writerow([tag,c,v[0],o,r,b,i,ordered,*ev])
        print(tag,c,o,ev)
