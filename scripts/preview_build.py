"""把 kaggle-playbook 渲染成自包含的 HTML 文档站（本地预览 + 部署通用）。

用法：
    python scripts/preview_build.py                # 本地生成 _preview/（含 figures/）
    python scripts/preview_build.py --out dist      # CI 用：生成 dist/
本地浏览：在仓库根 python -m http.server 8000 → 打开 /_preview/index.html（或部署后的 /dist）
"""
import re
import shutil
import argparse
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent

CSS = """
:root{--fg:#1f2328;--muted:#57606a;--accent:#2f6fed;--border:#d0d7de;--bg:#fff;--code:#0d1117;}
*{box-sizing:border-box;}
body{margin:0;font-family:'Segoe UI','Microsoft YaHei',system-ui,sans-serif;color:var(--fg);
  line-height:1.75;background:#f6f8fa;}
.nav{position:sticky;top:0;z-index:9;background:#fff;border-bottom:1px solid var(--border);
  padding:10px 18px;display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center;box-shadow:0 1px 6px rgba(0,0,0,.05);}
.nav a{color:var(--muted);text-decoration:none;font-size:13px;padding:3px 8px;border-radius:6px;}
.nav a:hover{background:#eef3ff;color:var(--accent);}
.nav a.active{background:var(--accent);color:#fff;}
.nav .grp{font-size:12px;color:#8b949e;margin:0 2px 0 8px;}
.wrap{max-width:900px;margin:0 auto;padding:26px 30px 80px;background:var(--bg);
  min-height:100vh;box-shadow:0 0 0 1px var(--border);}
h1{font-size:30px;border-bottom:2px solid var(--border);padding-bottom:12px;margin-top:6px;}
h2{font-size:23px;margin-top:34px;border-bottom:1px solid var(--border);padding-bottom:6px;}
h3{font-size:18px;margin-top:24px;color:#24292f;}
a{color:var(--accent);}
img{max-width:100%;height:auto;display:block;margin:18px auto;border:1px solid var(--border);
  border-radius:8px;box-shadow:0 3px 14px rgba(0,0,0,.08);}
table{border-collapse:collapse;width:100%;margin:16px 0;font-size:14.5px;display:block;overflow-x:auto;}
th,td{border:1px solid var(--border);padding:8px 12px;text-align:left;vertical-align:top;}
th{background:#f0f3f6;font-weight:600;}
tr:nth-child(even){background:#fafbfc;}
code{background:#eff1f3;padding:2px 6px;border-radius:5px;font-size:.9em;
  font-family:'Cascadia Code',Consolas,monospace;}
pre{background:var(--code);color:#e6edf3;padding:16px 18px;border-radius:10px;overflow-x:auto;line-height:1.55;}
pre code{background:none;color:inherit;padding:0;}
blockquote{margin:16px 0;padding:10px 18px;border-left:4px solid var(--accent);
  background:#eef3ff;color:#2b3440;border-radius:0 8px 8px 0;}
blockquote p{margin:6px 0;}
hr{border:none;border-top:1px solid var(--border);margin:28px 0;}
ul,ol{padding-left:26px;}
.footer{color:#8b949e;font-size:12px;text-align:center;margin-top:50px;}
"""


def rewrite(src_md: str) -> str:
    """图片路径统一到站点根下的 figures/；md 链接改成同级 html。"""

    def img(m):
        alt, path = m.group(1), m.group(2).split("#")[0]
        name = path.split("/")[-1]
        return f"![{alt}](figures/{name})"

    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", img, src_md)

    def link(m):
        label, target = m.group(1), m.group(2)
        if target.startswith(("http://", "https://", "mailto:", "#")):
            return m.group(0)
        path, frag = (target.split("#", 1) + ["", ""])[:2]
        frag = ("#" + frag) if frag else ""
        base = path.split("/")[-1]
        if base.endswith(".md"):
            return f"[{label}]({base[:-3]}.html{frag})"
        if base.upper() == "LICENSE":
            return label  # 站点内不做跳转
        return m.group(0)

    return re.sub(r"(?<!!)\[([^\]]+)\]\(([^)]+)\)", link, text)


def build(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    pages = [("index.html", "首页", ROOT / "README.md")]
    for md in sorted((ROOT / "docs").glob("*.md")):
        pages.append((md.stem + ".html", md.stem, md))
    for md in sorted((ROOT / "cases").glob("*.md")):
        pages.append((md.stem + ".html", "案例 " + md.stem.split("-")[0], md))

    def nav(current):
        parts = ['<div class="nav">',
                 f'<a href="index.html" class="{"active" if current == "index.html" else ""}">🏠 首页</a>',
                 '<span class="grp">方法论</span>']
        for f, name, _ in pages:
            if f.startswith("index"):
                continue
            cls = "active" if f == current else ""
            parts.append(f'<a href="{f}" class="{cls}">{name}</a>')
        parts.append("</div>")
        return "".join(parts)

    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc", "sane_lists", "attr_list"])
    for out_name, title, src in pages:
        md.reset()
        body = md.convert(rewrite(src.read_text(encoding="utf-8")))
        html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Kaggle Playbook</title><style>{CSS}</style></head><body>
{nav(out_name)}
<div class="wrap">{body}
<div class="footer">Kaggle 竞赛方法论 Playbook</div></div></body></html>"""
        (out_dir / out_name).write_text(html, encoding="utf-8")
        print("rendered", out_name)

    # 复制图片/动画，使站点自包含
    dst_fig = out_dir / "figures"
    if dst_fig.exists():
        shutil.rmtree(dst_fig)
    shutil.copytree(ROOT / "figures", dst_fig)
    print("copied figures ->", dst_fig)
    print("Done ->", out_dir)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "_preview"), help="输出目录")
    args = ap.parse_args()
    build(Path(args.out))