#!/bin/bash
# parallel ranged download: pget.sh URL OUT N
URL=$1; OUT=$2; N=${3:-16}
SIZE=$(curl -sIL "$URL" | grep -i '^content-length' | tail -1 | tr -dc '0-9')
CH=$(( (SIZE + N - 1) / N ))
for i in $(seq 0 $((N-1))); do
  S=$((i*CH)); E=$((S+CH-1)); [ $E -ge $SIZE ] && E=$((SIZE-1))
  P=$OUT.part$i
  ( while true; do HAVE=$( [ -f $P ] && stat -c %s $P || echo 0 ); NEED=$((E-S+1)); [ $HAVE -ge $NEED ] && break; curl -sL --retry 5 -m 3600 -r $((S+HAVE))-$E "$URL" >> $P || sleep 3; done ) &
done
wait
cat $(for i in $(seq 0 $((N-1))); do echo $OUT.part$i; done) > $OUT && rm -f $OUT.part* && echo DONE $(stat -c %s $OUT) $SIZE
