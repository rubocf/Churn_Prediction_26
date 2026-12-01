#!/bin/zsh
# Estimated progress inside the current fold of the TabM / RealMLP run (exp12_tabdl.py).
LOG=/private/tmp/claude-501/-Users-abdelilahnossair-Desktop-X-2026-2027-Python-for-Data-Science-Project-Curn/899acc73-26f7-44f7-bc9f-5d7766c6b934/tasks/boqpwxsgl.output
PID=$(pgrep -f "python.* exp12_tabdl.py (tabm|realmlp)$" | head -1)
[ -z "$PID" ] && { echo "not running"; tail -3 $LOG; exit; }
MODEL=$(ps -o args= -p $PID | awk '{print $NF}')
ET=$(ps -o etime= -p $PID | tr -d ' ')
# etime format [[dd-]hh:]mm:ss -> seconds
SEC=$(echo $ET | awk -F'[-:]' '{n=NF; s=$n+60*$(n-1); if(n>=3)s+=3600*$(n-2); if(n>=4)s+=86400*$(n-3); print s}')
LAST=$(grep "^$MODEL fold" $LOG | tail -1 | sed -E 's/.*\(([0-9]+)s\).*/\1/'); LAST=${LAST:-0}
DONE=$(grep -c "^$MODEL fold" $LOG)
PER=$(( DONE > 0 ? LAST / DONE : 1300 ))
IN=$(( SEC - LAST ))
echo "$MODEL: $DONE/5 folds done | fold $((DONE+1)) running for $((IN/60)) min (~$(( 100*IN/PER ))% of a typical $((PER/60))-min fold)"
