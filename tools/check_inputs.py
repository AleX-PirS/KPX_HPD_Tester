"""Verify the supplied work archive and comparing nested binaries without execution."""
import argparse
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile


def digest(blob):
    return sha256(blob).hexdigest()


def cpio_entries(compressed):
    data = gzip.decompress(compressed)
    position = 0
    while position + 110 <= len(data):
        header = data[position:position + 110]
        if header[:6] not in (b'070701', b'070702'):
            raise ValueError('expected CPIO newc')
        attrs = [int(header[i:i+8],16) for i in range(6,110,8)]
        count, name_len = attrs[6], attrs[11]
        name = data[position+110:position+110+name_len-1].decode('utf-8')
        start = (position + 110 + name_len + 3) & ~3
        if name == 'TRAILER!!!':
            return
        if start+count > len(data):
            raise ValueError('truncated CPIO member')
        yield name, data[start:start+count]
        position = (start + count + 3) & ~3
    raise ValueError('missing CPIO trailer')


def verify(source):
    with ZipFile(source) as outer:
        entries = json.loads(outer.read('00_START/MANIFEST.json'))
        receipt = []
        for entry in entries:
            member = outer.read(entry['path'])
            measured = (len(member),digest(member))
            if measured != (entry['bytes'],entry['sha256']):
                raise ValueError(f'bad input checksum: {entry["path"]}')
        with ZipFile(BytesIO(outer.read('01_current_windows/proga.zip'))) as packaged:
            executable = outer.read('01_current_windows/mgpd32x32v2_v2.05_ORIGINAL.exe')
            if executable != packaged.read('mgpd32x32v2.exe'):
                raise ValueError('EXE in package differs from original')
            v200 = packaged.read('docs/rootfs.cpio.gz')
        sd = next(n for n in outer.namelist() if '/containers/' in n and n.endswith('.zip'))
        with ZipFile(BytesIO(outer.read(sd))) as card:
            if card.read('rootfs.cpio.gz') != v200:
                raise ValueError('SD image rootfs differs from proga.zip')
        v201 = outer.read('03_plc/containers/rootfs_standalone_v2.01.cpio.gz')
        for version, archive in [('2.00',v200),('2.01',v201)]:
            inner = dict(cpio_entries(archive))
            elf_name = f'03_plc/elf/sila_mgpd_server_v{version}.elf'
            elf = outer.read(elf_name)
            if elf != inner['usr/local/bin/sila_mgpd_server.elf']:
                raise ValueError(f'{elf_name} differs from its rootfs')
            receipt.append({'version':version,'server_sha256':digest(elf),'rootfs_sha256':digest(archive),
                            'advertizer_sha256':digest(inner['usr/local/bin/sila_mgpd_advertizer.elf']),
                            'spidev_sha256':digest(inner['lib/modules/6.12.59/kernel/drivers/spi/spidev.ko']),
                            'spidev_options':inner['etc/modprobe.d/spidev.conf'].decode().strip()})
    return {'checksums_passed':len(entries),'windows_v205_exe_sha256':digest(executable),'server_containers':receipt}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive', type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.archive),indent=2))


if __name__ == '__main__':
    main()
