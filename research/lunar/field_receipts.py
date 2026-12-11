"""Canonicalize integral transmission counts for the locked field-analysis reader."""
import csv
from decimal import Decimal
import hashlib

from .decision_experiment import file_sha
from .field_trial import OUT, analyze, sealed
from .ship_mission import read,save


def prepare():
    sealed()
    path=OUT/"receipt_format.json"
    recorded=read(path) if path.exists() else {}
    for source in sorted((OUT/"episodes").rglob("*.csv")):
        key=source.as_posix()
        before=file_sha(source)
        if key in recorded and recorded[key]["canonical_sha256"]==before:
            continue
        with source.open(newline="") as stream:
            reader=csv.DictReader(stream)
            fields=reader.fieldnames
            rows=list(reader)
        for row in rows:
            value=Decimal(row["sends"])
            if not value.is_finite() or value!=int(value) or not 0<=value<=64:
                raise ValueError(f"Invalid transmission count in {source}")
            row["sends"]=str(int(value))
        temp=source.with_suffix(".partial")
        with temp.open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        after=hashlib.sha256(temp.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
        if key in recorded and (before!=recorded[key]["simulator_sha256"] or after!=recorded[key]["canonical_sha256"]):
            raise ValueError(f"Repeated field rollout differs from its archive: {source}")
        temp.replace(source)
        recorded[key]={"simulator_sha256":before,"canonical_sha256":after}
    save(path,recorded)


if __name__=="__main__":
    prepare()
    analyze(False)
