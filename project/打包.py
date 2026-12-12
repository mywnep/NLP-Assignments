import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    project = Path(__file__).resolve().parent
    source = project / "l6-pi"
    manifest_file = source / "manifest.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    report = manifest["submission"]["report"]
    files = {}
    for name, expected in manifest["sha256"].items():
        contents = (source / name).read_bytes()
        digest = hashlib.sha256(contents).hexdigest()
        if name == report:
            manifest["sha256"][name] = digest
        elif digest != expected:
            raise SystemExit(f"工程文件 {name} 的 SHA-256 与原复验记录不符。")
        files[name] = contents
    files[manifest_file.name] = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    target = project / "Pi工具调用-单人提交包.zip"
    with TemporaryDirectory(dir=project) as work:
        archive = Path(work) / target.name
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=9) as bundle:
            for name, contents in files.items():
                bundle.writestr("Pi工具调用/" + name, contents)
        with ZipFile(archive) as bundle:
            for name, contents in files.items():
                if bundle.read("Pi工具调用/" + name) != contents:
                    raise OSError(f"压缩包内的 {name} 与源文件内容不符。")
        updated_manifest = Path(work) / manifest_file.name
        updated_manifest.write_bytes(files[manifest_file.name])
        updated_manifest.replace(manifest_file)
        archive.replace(target)
    print(f"已打包并核对 {len(files)} 份文件：{target.name}")


if __name__ == "__main__":
    main()
