"""Offline check of the two historical v06.5 operator bundles."""

import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from mgpd_direct.engine import PhysicalFrame
from mgpd_direct.matrix import WINDOWS


def inspect(path):
    with ZipFile(path) as archive:
        def file(suffix):
            (name,)=tuple(n for n in archive.namelist() if n.endswith(suffix))
            return archive.read(name)
        before=json.loads(file("/before.json"))
        summary=json.loads(file("/preconfigured_background.json"))
        header,sep,raw=file(".frame").partition(b"\n")
        meta=json.loads(header)
        if not sep or len(raw)!=6144 or meta.get("source")!="BAGET_DIRECT_PRECONFIGURED_BACKGROUND":
            raise ValueError("unexpected frame format")
        buffers=tuple(raw[i:i+2048] for i in range(0,6144,2048))
        hashes=[sha256(b).hexdigest() for b in buffers]
        if hashes!=meta["buffer_sha256"] or any(summary[k]!=v for k,v in meta.items()):
            raise ValueError("raw frame, header and summary disagree")
        frame=PhysicalFrame.from_buffers(buffers,meta)
        channels={}
        for name,counter in WINDOWS.items():
            samples=[(r,c,frame.count(counter,r,c)[0]) for r in range(32) for c in range(16,32)]
            channels[name]=dict(positive=[dict(row=r,col=c,count=v) for r,c,v in samples if v],
                                invalid=sum(v is None for _,_,v in samples),
                                count_sum=sum(v or 0 for _,_,v in samples))
        rows=[json.loads(line) for line in file("/wire.jsonl").splitlines()]
        tx=[i for i,row in enumerate(rows) if row["direction"]=="tx_attempt"]
        exchanges=[]
        for i,j in zip(tx,tx[1:]+[len(rows)]):
            request=bytes.fromhex(rows[i]["hex"])
            if not request.startswith((b"SPI READ CMD 85 ",b"SPI READ CMD 86 ",b"SPI READ CMD 87 ")):
                continue
            responses=rows[i+1:j]
            response=b"".join(bytes.fromhex(r["hex"]) for r in responses)
            buffer=buffers[len(exchanges)]
            if response!=request+buffer:
                raise ValueError("FIFO stream differs from the saved frame")
            exchanges.append(dict(ms=(responses[-1]["monotonic_ns"]-rows[i]["monotonic_ns"])/1e6,
                                  request_ns=rows[i]["monotonic_ns"],last_response_ns=responses[-1]["monotonic_ns"]))
        if len(exchanges)!=3:
            raise ValueError("expected three FIFO exchanges")
        if summary["icr_after"]!="0x01550000" or summary["icr_ready"]!="0x04400200":
            raise ValueError("unexpected confirmed ICR")
        return dict(archive=Path(path).name,archive_sha256=sha256(Path(path).read_bytes()).hexdigest(),
                    attempt_id=meta["attempt_id"],matrix_sha256=meta["cfg_reference"],
                    kipix_sha256=sha256(bytes.fromhex(before["kipix_hex"])).hexdigest(),
                    dcr_hex=before["dcr_hex"],pol=before["pins"]["POL"],sclk_mhz=meta["requested_sclk_mhz"],
                    fclk_mhz=meta["fclk_mhz"],icr_after=meta["icr_after"],data_bytes=len(raw),
                    channels=channels,frame_ms=1000*meta["elapsed_s"],fifo_ms=[x["ms"] for x in exchanges],
                    fifo_span_ms=(exchanges[-1]["last_response_ns"]-exchanges[0]["request_ns"])/1e6)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives",type=Path,nargs="+")
    args=parser.parse_args()
    print(json.dumps([inspect(a) for a in args.archives],indent=2,ensure_ascii=False))
