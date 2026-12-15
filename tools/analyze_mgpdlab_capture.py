"""Read the supplied Ethernet PCAPNG and DIRECT JSONL, without using network I/O."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import ipaddress
import json
import re
import struct

SPI=re.compile(rb"SPI (READ|WRITE) CMD (\d+) ADDR (\d+) SIZE (\d+) FRQ (\d+) MHz\r\n")
PORTS=(7756,7757)

@dataclass(frozen=True)
class Packet:
    number:int
    stamp:int
    src:tuple
    dst:tuple
    seq:int
    flags:int
    payload:bytes

def packets(path):
    raw=Path(path).read_bytes()
    if raw[:4]!=bytes.fromhex("0a0d0d0a"):
        raise ValueError("not a pcapng capture")
    endian="<" if raw[8:12]==bytes.fromhex("4d3c2b1a") else ">"
    word=struct.Struct(endian+"I")
    link=[]
    idx=0
    count=0
    result=[]
    while idx<len(raw):
        kind,size=struct.unpack_from(endian+"II",raw,idx)
        if size<12 or size%4 or idx+size>len(raw) or word.unpack_from(raw,idx+size-4)[0]!=size:
            raise ValueError("invalid pcapng block")
        block=raw[idx+8:idx+size-4]
        idx+=size
        if kind==1:
            medium=struct.unpack_from(endian+"H",block)[0]
            denominator=1_000_000
            p=8
            while p+4<=len(block):
                key,length=struct.unpack_from(endian+"HH",block,p)
                value=block[p+4:p+4+length]
                if key==9 and length==1:
                    n=value[0]
                    denominator=(2 if n&128 else 10)**(n&127)
                p+=4+((length+3)//4)*4
            link.append((medium,denominator))
        elif kind==6:
            count+=1
            iface,high,low,caplen,actual=struct.unpack_from(endian+"IIIII",block)
            if caplen>len(block)-20 or caplen>actual:
                raise ValueError("truncated capture block")
            medium,denominator=link[iface]
            stamp=(((high<<32)|low)*1_000_000_000)//denominator
            if medium!=1:
                raise ValueError(f"unsupported link type {medium}")
            ethernet=block[20:20+caplen]
            if len(ethernet)<14:
                continue
            ether_type=int.from_bytes(ethernet[12:14],"big")
            pos=14
            while ether_type in (0x8100,0x88a8):
                ether_type=int.from_bytes(ethernet[pos+2:pos+4],"big")
                pos+=4
            if ether_type!=0x0800:
                continue
            ip=ethernet[pos:]
            if len(ip)<20 or ip[0]>>4!=4 or ip[9]!=6:
                continue
            if int.from_bytes(ip[6:8],"big")&0x3fff:
                raise ValueError("fragmented TCP IP datagram")
            total=int.from_bytes(ip[2:4],"big")
            ihl=(ip[0]&15)*4
            if len(ip)<total or not 20<=ihl<=total-20:
                raise ValueError("truncated IPv4/TCP")
            tcp=ip[ihl:total]
            source,dest,seq=struct.unpack_from(">HHI",tcp)
            if source not in PORTS and dest not in PORTS:
                continue
            length=(tcp[12]>>4)*4
            if not 20<=length<=len(tcp):
                raise ValueError("invalid TCP header")
            src=(str(ipaddress.IPv4Address(ip[12:16])),source)
            dst=(str(ipaddress.IPv4Address(ip[16:20])),dest)
            result.append(Packet(count,stamp,src,dst,seq,tcp[13],tcp[length:]))
    return count,result

def reassemble(rows):
    syn=next((x for x in rows if x.flags&2),None)
    base=((syn.seq+1)&0xffffffff) if syn else min(x.seq for x in rows)
    buf={}
    duplicate=0
    for p in rows:
        if not p.payload:
            continue
        seq=(p.seq+bool(p.flags&2)-base)&0xffffffff
        if seq>=2**31:
            raise ValueError("unexpected TCP sequence before anchor")
        for i,v in enumerate(p.payload,seq):
            if i in buf:
                if buf[i][0]!=v:
                    raise ValueError(f"conflicting TCP overlap in frame {p.number}")
                duplicate+=1
            else:
                buf[i]=(v,p)
    if set(buf)!=set(range(len(buf))):
        raise ValueError("TCP capture gap")
    return bytes(buf[i][0] for i in range(len(buf))),[buf[i][1] for i in range(len(buf))],duplicate

def parse_requests(stream):
    start=0
    while start<len(stream):
        end=stream.index(b"\r\n",start)+2
        head=stream[start:end]
        spi=SPI.fullmatch(head)
        body=0
        if spi and spi[1]==b"WRITE":
            body=int(spi[4])
        elif head.startswith(b"I2C WRITE "):
            size=re.search(rb" SIZE (\d+)\r\n",head)
            if not size:
                raise ValueError(head)
            body=int(size[1])
        stop=end+body
        if stop>len(stream):
            raise ValueError("short client command")
        yield (start,stop,head,stream[end:stop],spi)
        start=stop

def capture(path):
    count,rows=packets(path)
    flows=defaultdict(list)
    for p in rows:
        flows[(p.src,p.dst)].append(p)
    out={"packets":count,"flows":[],"operations":[]}
    cfg=[]
    channels=[]
    for (client,server),client_rows in flows.items():
        if server[1] not in PORTS:
            continue
        server_rows=flows[(server,client)]
        tx,txp,txd=reassemble(client_rows)
        rx,rxp,rxd=reassemble(server_rows)
        out["flows"].append(dict(port=server[1],client_packets=len(client_rows),server_packets=len(server_rows),
            client_bytes=len(tx),server_bytes=len(rx),duplicate_client_bytes=txd,duplicate_server_bytes=rxd,
            handshake=[p.number for p in (*client_rows,*server_rows) if p.flags&2]))
        if server[1]!=7756:
            continue
        pos=0
        for n,(start,stop,head,body,spi) in enumerate(parse_requests(tx),1):
            end=rx.index(b"\r\n",pos)+2
            reply=rx[pos:end]
            rb=int(spi[4]) if spi and spi[1]==b"READ" else 0
            next_pos=end+rb
            if next_pos>len(rx):
                raise ValueError("short server payload")
            data=rx[end:next_pos]
            note=None
            cmd=head.decode("ascii").rstrip()
            record=dict(index=n,command=cmd,request_first_frame=txp[start].number,request_last_frame=txp[stop-1].number,
                        response_first_frame=rxp[pos].number,response_last_frame=rxp[next_pos-1].number,
                        start_ns=txp[start].stamp,request_end_ns=txp[stop-1].stamp,response_start_ns=rxp[pos].stamp,
                        end_ns=rxp[next_pos-1].stamp,response_payload_bytes=len(data))
            if spi:
                action=spi[1]
                opcode,address,size,mhz=map(int,spi.groups()[1:])
                record.update(opcode=opcode,address=address,size=size,sclk_mhz=mhz,op=action.decode())
                if address==0 and size==4:
                    record["icr"]=f"0x{int.from_bytes(data if action==b'READ' else body,'little'):08X}"
                elif address in (32,64204,4096) and size<=32:
                    record["value_hex"]=(data if action==b"READ" else body).hex()
                elif opcode==120:
                    cfg.append(body)
                    record.update(body_sha256=sha256(body).hexdigest(),
                                  echo_matches=(reply==head), echo_suffix_matches=(reply[4:]==head[4:]),
                                  overwritten_bytes_match_tail=(reply[:4]==body[-4:]))
                    note="observed malformed CFG reply" if reply!=head else "CFG echo"
                elif opcode in (85,86,87):
                    channels.append((opcode,data))
                    record["body_sha256"]=sha256(data).hexdigest()
                if opcode!=120 and reply!=head:
                    raise ValueError(f"other SPI echo differs at operation {n}")
            else:
                record["reply"]=reply.decode("ascii",errors="backslashreplace").rstrip()
                if head.startswith(b"I2C WRITE"):
                    record["body_hex"]=body.hex()
            if note:
                record["note"]=note
            out["operations"].append(record)
            pos=next_pos
        if pos!=len(rx):
            raise ValueError("unassociated payload")
    return out,cfg,channels

def compare_files(pcapng,wire_path):
    out,cfg,_=capture(pcapng)
    wire=[json.loads(line) for line in Path(wire_path).read_text(encoding="utf-8").splitlines()]
    frames=[bytes.fromhex(row["hex"]) for row in wire if row["direction"]=="tx_attempt"]
    direct=[item.split(b"\r\n",1)[1] for item in frames if item.startswith(b"SPI WRITE CMD 120 ")]
    if len(direct)!=1 or len(cfg)!=1:
        raise ValueError("the two inputs must each contain one complete CFG transaction")
    a,b=cfg[0],direct[0]
    out["comparison"]=dict(differing_bytes=sum(x!=y for x,y in zip(a,b))+abs(len(a)-len(b)),
                           mgpdlab_length=len(a),direct_length=len(b),mgpdlab_sha256=sha256(a).hexdigest(),
                           direct_sha256=sha256(b).hexdigest())
    out["direct_commands"]=len(frames)
    out["direct_operations"]=[]
    for i,packet in enumerate(frames,1):
        header,delimiter,body=packet.partition(b"\r\n")
        if not delimiter:
            raise ValueError(f"missing header terminator in direct command {i}")
        row=dict(index=i,command=header.decode("ascii"),request_payload_bytes=len(body))
        m=SPI.fullmatch(header+delimiter)
        if m and m[1]==b"WRITE" and m[2]==b"2" and m[3]==b"0" and len(body)==4:
            row["icr"]=f"0x{int.from_bytes(body,'little'):08X}"
        out["direct_operations"].append(row)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pcapng",type=Path)
    parser.add_argument("wire_jsonl",type=Path)
    parser.add_argument("output_json",type=Path)
    args=parser.parse_args()
    doc=compare_files(args.pcapng,args.wire_jsonl)
    args.output_json.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
