"""Extract the nine v2.05 FCLK banks by static disassembly of the supplied PE."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess


EXE_SHA = '3a9d73a0a4954e65b2527376626215da9694ca8573b49e551372fa207f915186'
COMMON_ALIASES = {'eax':'rax','ebx':'rbx','ecx':'rcx','edx':'rdx','esi':'rsi','edi':'rdi','ax':'rax'}


def extract(path):
    if sha256(path.read_bytes()).hexdigest() != EXE_SHA:
        raise ValueError('only the exact stock v2.05 EXE is accepted by these VA bounds')
    text = subprocess.check_output(['objdump','-d','-Mintel','--no-show-raw-insn',
                                   '--start-address=0x40d9ab','--stop-address=0x40de4a', str(path)],
                                   text=True)
    registers, memory = {}, {}
    for match in re.finditer(r'^\s*[0-9a-f]+:\s+(lea|movabs|mov)\s+([^,\n]+),([^\s#]+)', text, re.M):
        op, dst, src = match.groups()
        dst = dst.replace(' ', '')
        if op == 'lea':
            relative = re.fullmatch(r'\[rbx\+0x([0-9a-f]+)\]', src)
            if relative:
                registers[dst] = int(relative[1],16)
        elif dst.endswith(']') and '[rbx+' in dst:
            pointer = re.search(r'(QWORD|DWORD|WORD|BYTE)PTR\[rbx\+0x([0-9a-f]+)\]', dst)
            if pointer:
                n = {'QWORD':8,'DWORD':4,'WORD':2,'BYTE':1}[pointer[1]]
                try:
                    value = int(src, 16) if src.startswith('0x') else registers[COMMON_ALIASES.get(src,src)]
                except KeyError:
                    continue
                address = int(pointer[2],16)
                for i in range(n):
                    memory[address+i] = value >> (8*i) & 255
        elif src.startswith('0x') and '[' not in dst:
            registers[COMMON_ALIASES.get(dst,dst)] = int(src,16)

    def read(offset,count):
        return bytes(memory[offset+i] for i in range(count))

    banks = {}
    for i in range(9):
        frequency = int.from_bytes(read(0xc588+4*i,4),'little')
        address = int.from_bytes(read(0xc540+8*i,8),'little')
        data = read(address,60)
        if data[:2] != b'\x03\xff' or data[-2:] != b'\x03\xfe':
            raise ValueError('bank data are outside constructor bounds')
        banks[frequency] = dict(board_offset=f'0x{address:x}', pairs=data.hex(' ',2), sha256=sha256(data).hexdigest())
    return banks


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('exe', type=Path)
    print(json.dumps(extract(parser.parse_args().exe),indent=2))
