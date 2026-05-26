from __future__ import annotations

import argparse
import html
from pathlib import Path


def render_markdown_like_text(markdown: str) -> str:
    body = []
    in_list = False
    for raw_line in markdown.splitlines():
        line = raw_line.rstrip()
        if not line:
            if in_list:
                body.append("</ul>")
                in_list = False
            continue
        if line.startswith("# "):
            body.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            body.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("### "):
            body.append(f"<h3>{html.escape(line[4:])}</h3>")
        elif line.startswith("- "):
            if not in_list:
                body.append("<ul>")
                in_list = True
            body.append(f"<li>{html.escape(line[2:])}</li>")
        elif line.startswith("|"):
            body.append(f"<pre>{html.escape(line)}</pre>")
        else:
            if in_list:
                body.append("</ul>")
                in_list = False
            body.append(f"<p>{html.escape(line)}</p>")
    if in_list:
        body.append("</ul>")
    return "\n".join(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a lightweight HTML version of the manuscript.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source = Path(args.input)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rendered = render_markdown_like_text(source.read_text(encoding="utf-8"))
    html_doc = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>{html.escape(source.stem)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; line-height: 1.55; max-width: 900px; margin: 48px auto; padding: 0 24px; }}
    h1, h2, h3 {{ line-height: 1.2; }}
    pre {{ background: #f6f8fa; padding: 8px; overflow-x: auto; }}
  </style>
</head>
<body>
{rendered}
</body>
</html>
"""
    output.write_text(html_doc, encoding="utf-8")
    print(f"Rendered {output}")


if __name__ == "__main__":
    main()

