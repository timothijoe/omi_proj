"""Controller firmware update (2026-11-06: 00040702 -> 4.8 with the colleague's FX_FUSION_1004008.UPDATE).

  backup  link with the *current* SDK, read the controller version and pull robot.ini plus every
          bin/lib/Shell/cfg_default file the update replaces; pack them as a rollback .UPDATE
  update  link with the current SDK, send the .UPDATE (robot.ini is NOT sent, the controller keeps
          its own), set the update flag and reboot; the controller applies it while booting
  check   link with a given SDK, print SDK/controller versions and one joint snapshot

The update only replaces /home/FUSION/{bin,lib,Shell} and Config/cfg_default (see the package's
FXAutoRun.sh); Config/cfg/robot.ini (this robot's parameters) is untouched when no ini is sent.
Rollback: `update --package <backup>/rollback.UPDATE --sdk <4.8 dir>`.
Nothing here moves the arm. The receiver must be off (the controller accepts one link).

  python -m attention_insertion.tools.controller_update backup
  python -m attention_insertion.tools.controller_update update --backup local/controller_backup/<time>
  python -m attention_insertion.tools.controller_update check --sdk local/vendor/sdk00040800
"""
import argparse
import datetime
import hashlib
import io
import ipaddress
import json
import sys
import tarfile
import time
from pathlib import Path

from ..interfaces.sdk_readonly import ROBOT_IP, SDK_DIR, ReadonlyLink, load_vendor_sdk

ROOT = Path(__file__).resolve().parents[2]
NEW_SDK = ROOT / 'local/vendor/sdk00040800'
PACKAGE = NEW_SDK / 'firmware/FX_FUSION_1004008.UPDATE'
BACKUP_DIR = ROOT / 'local/controller_backup'
REMOTE_INI = '/home/FUSION/Config/cfg/robot.ini'


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def link(sdk_dir, robot_ip=ROBOT_IP):
    sdk = load_vendor_sdk(sdk_dir)
    native = sdk.GentoRobot(precision=9)
    ret = native.link(*ipaddress.IPv4Address(robot_ip).packed, log_level=sdk.FXLogMask.FX_LOG_ERROR_FLAG)
    if ret < 0:
        native.cleanup()
        raise RuntimeError(f'link failed ({ret}); -4 = SDK/controller version mismatch; or the receiver is running')
    return native


def package_members(package):
    """Regular files of an .UPDATE tar, as paths below update_package/."""
    with tarfile.open(package) as tar:
        return [m.name.split('/', 1)[1] for m in tar.getmembers() if m.isfile()]


def remote_path(member):
    top, rest = member.split('/', 1) if '/' in member else (member, '')
    return {'bin': '/home/FUSION/bin/', 'lib': '/home/FUSION/lib/', 'Shell': '/home/FUSION/Shell/',
            'cfg_default': '/home/FUSION/Config/cfg_default/'}.get(top, '') + rest if rest else None


def cmd_backup(args):
    out = BACKUP_DIR / datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    (out / 'files').mkdir(parents=True)
    native = link(args.sdk)
    try:
        versions = dict(sdk=native.get_sdk_version(), controller=native.get_controller_version())
        print('版本：', versions)
        got, missing = {}, []
        for member in [None] + package_members(args.package):
            remote = REMOTE_INI if member is None else remote_path(member)
            if remote is None:
                continue
            local = out / 'files' / ('robot.ini' if member is None else member)
            local.parent.mkdir(parents=True, exist_ok=True)
            if native.recv_file(str(local), remote) == 0 and local.exists():
                got[remote] = sha256(local)
            else:
                missing.append(remote)
                local.unlink(missing_ok=True)
    finally:
        native.unlink()
        native.cleanup()
    if REMOTE_INI not in got:
        raise RuntimeError('could not read robot.ini; not safe to update')
    # rollback package: same layout and FXAutoRun.sh as the new one, with the files read back
    with tarfile.open(args.package) as tar:
        autorun = tar.extractfile('update_package/FXAutoRun.sh').read()
    with tarfile.open(out / 'rollback.UPDATE', 'w', format=tarfile.GNU_FORMAT) as tar:
        info = tarfile.TarInfo('update_package/FXAutoRun.sh')
        info.size, info.mode = len(autorun), 0o755
        tar.addfile(info, io.BytesIO(autorun))
        for f in sorted((out / 'files').rglob('*')):
            if f.is_file() and f.name != 'robot.ini':
                tar.add(f, 'update_package/' + str(f.relative_to(out / 'files')))
    doc = dict(time=out.name, versions=versions, sdk_dir=str(args.sdk), package=str(args.package),
               package_sha256=sha256(args.package), files=got, not_on_controller=missing,
               rollback_sha256=sha256(out / 'rollback.UPDATE'))
    (out / 'backup.json').write_text(json.dumps(doc, ensure_ascii=False, indent=1))
    print(f'读回 {len(got)} 个文件，控制器上没有的 {len(missing)} 个：', missing)
    print('备份：', out)
    return 0


def cmd_update(args):
    backup = json.loads((Path(args.backup) / 'backup.json').read_text()) if args.backup else None
    if backup is None and not args.no_backup:
        raise SystemExit('give --backup <dir from the backup step> (or --no-backup)')
    native = link(args.sdk)
    try:
        versions = dict(sdk=native.get_sdk_version(), controller=native.get_controller_version())
        print('升级前版本：', versions)
        if backup and backup['versions']['controller'] != versions['controller']:
            raise RuntimeError('controller version differs from the backup; back up again')
        print('发送升级包', args.package, sha256(args.package)[:12], '…')
        ret = native.system_update(str(args.package), None)
        if ret != 0:
            raise RuntimeError(f'system_update returned {ret}; nothing applied yet (applies only on reboot)')
        print('升级包已送到控制器并设置了升级标志；重启控制器…')
        ret = native.reboot()
        print('reboot 返回', ret)
        if ret != 0:
            raise RuntimeError(f'reboot rejected ({ret}; -6 = an arm/head/body is not IDLE or ERROR). '
                               'Package and update flag are already on the controller; it applies on the next reboot')
        time.sleep(1.)
    finally:
        native.unlink()
        native.cleanup()
    print('控制器重启中（约 1–2 分钟）。之后：controller_update check --sdk', NEW_SDK.relative_to(ROOT))
    return 0


def cmd_check(args):
    with ReadonlyLink(sdk_dir=args.sdk) as link_:
        print('SDK / 控制器版本：', link_.versions)
        snap = link_.snapshot()
        print('左臂关节（deg）：', [round(v, 3) for v in snap['q_deg']], '抖动', round(snap['spread_deg'], 4))
        print('控制器工具设置：', snap['controller_tool'])
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    for name in ('backup', 'update', 'check'):
        s = sub.add_parser(name)
        s.add_argument('--sdk', type=Path, default=NEW_SDK if name == 'check' else SDK_DIR)
        s.add_argument('--package', type=Path, default=PACKAGE)
    sub.choices['update'].add_argument('--backup')
    sub.choices['update'].add_argument('--no-backup', action='store_true')
    args = p.parse_args(argv)
    return dict(backup=cmd_backup, update=cmd_update, check=cmd_check)[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
