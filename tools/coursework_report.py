import re
import base64
from pathlib import Path

def md_to_html(md_path, html_path):
    md_path = Path(md_path)
    with open(md_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Keep the carousel's figures in the static report.
    content = re.sub(r'```carousel[^\n]*\n(.*?)```', r'\1', content, flags=re.DOTALL)
    content = re.sub(r'```mermaid.*?```', '<div class="diagram-box"><b>Architecture Pipeline:</b> Raw Data & Playlists &rarr; Cleaning & Imputation &rarr; PCA & SVD Latent Space &rarr; Bagging & Voting Ensembles &rarr; REST API & Web UI</div>', content, flags=re.DOTALL)

    def img_replace(match):
        alt = match.group(1)
        image = md_path.parent / match.group(2)
        if image.is_file():
            with image.open('rb') as img_f:
                b64 = base64.b64encode(img_f.read()).decode()
            return f'<div class="img-wrap"><img src="data:image/png;base64,{b64}" alt="{alt}"/><div class="caption">{alt}</div></div>'
        return ''

    content = re.sub(r'!\[(.*?)\]\((.*?)\)', img_replace, content)

    lines = content.split('\n')
    html_lines = []
    in_table = False
    table_rows = []
    in_code = False
    code_block = []

    for line in lines:
        line_s = line.strip()

        if line_s.startswith('```'):
            if in_code:
                in_code = False
                html_lines.append('<pre><code>' + '\n'.join(code_block) + '</code></pre>')
                code_block = []
            else:
                in_code = True
                code_block = []
            continue

        if in_code:
            code_block.append(line)
            continue

        if line_s.startswith('|') and line_s.endswith('|'):
            if '---' in line_s:
                continue
            cells = [c.strip() for c in line_s[1:-1].split('|')]
            if not in_table:
                in_table = True
                table_rows = ['<tr>' + ''.join(f'<th>{c}</th>' for c in cells) + '</tr>']
            else:
                table_rows.append('<tr>' + ''.join(f'<td>{c}</td>' for c in cells) + '</tr>')
            continue
        else:
            if in_table:
                html_lines.append('<table>' + ''.join(table_rows) + '</table>')
                in_table = False
                table_rows = []

        if line_s.startswith('# '):
            html_lines.append(f'<h1>{line_s[2:]}</h1>')
        elif line_s.startswith('## '):
            html_lines.append(f'<h2>{line_s[3:]}</h2>')
        elif line_s.startswith('### '):
            html_lines.append(f'<h3>{line_s[4:]}</h3>')
        elif line_s.startswith('#### '):
            html_lines.append(f'<h4>{line_s[5:]}</h4>')
        elif line_s.startswith('- '):
            html_lines.append(f'<li>{line_s[2:]}</li>')
        elif line_s.startswith('---'):
            html_lines.append('<hr/>')
        elif line_s:
            l = re.sub(r'\*\*(.*?)\*\*', r'<b>\1</b>', line_s)
            l = re.sub(r'\*(.*?)\*', r'<i>\1</i>', l)
            l = re.sub(r'`(.*?)`', r'<code>\1</code>', l)
            html_lines.append(f'<p>{l}</p>')

    if in_table:
        html_lines.append('<table>' + ''.join(table_rows) + '</table>')

    body = '\n'.join(html_lines)

    full_html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Practical Examination Report</title>
<style>
@page {{
    size: A4;
    margin: 1.5cm;
}}
body {{
    font-family: Arial, Helvetica, sans-serif;
    line-height: 1.45;
    color: #222;
    font-size: 10pt;
}}
h1 {{ font-size: 17pt; text-align: center; margin-bottom: 4px; color: #1a365d; }}
h2 {{ font-size: 13.5pt; text-align: center; margin-top: 0; margin-bottom: 4px; color: #2b6cb0; }}
h3 {{ font-size: 11.5pt; text-align: center; margin-top: 0; color: #4a5568; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; }}
h4 {{ font-size: 10.5pt; color: #2d3748; margin-top: 12px; margin-bottom: 4px; }}
hr {{ border: none; border-top: 1px solid #cbd5e0; margin: 10px 0; }}
table {{
    width: 100%;
    border-collapse: collapse;
    margin: 10px 0;
    font-size: 8.5pt;
    page-break-inside: avoid;
}}
th, td {{
    border: 1px solid #cbd5e0;
    padding: 5px 7px;
    text-align: left;
}}
th {{
    background-color: #edf2f7;
    font-weight: bold;
    color: #2d3748;
}}
tr:nth-child(even) {{ background-color: #f7fafc; }}
.img-wrap {{
    text-align: center;
    margin: 12px 0;
    page-break-inside: avoid;
}}
img {{
    max-width: 95%;
    max-height: 380px;
    height: auto;
    border: 1px solid #cbd5e0;
    border-radius: 4px;
}}
.caption {{
    font-size: 8pt;
    color: #718096;
    margin-top: 4px;
    font-style: italic;
}}
pre {{
    background-color: #f7fafc;
    border: 1px solid #e2e8f0;
    padding: 8px;
    border-radius: 4px;
    font-size: 8.5pt;
    overflow-x: auto;
    page-break-inside: avoid;
}}
code {{ font-family: monospace; }}
.diagram-box {{
    background: #ebf8ff;
    border: 1px solid #bee3f8;
    padding: 8px 12px;
    border-radius: 4px;
    color: #2b6cb0;
    margin: 8px 0;
    text-align: center;
    font-size: 9pt;
}}
li {{ margin-bottom: 3px; margin-left: 15px; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""

    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(full_html)
    print("Generated HTML successfully.")

if __name__ == '__main__':
    report_dir = Path(__file__).resolve().parents[1] / 'reports' / 'coursework'
    md_to_html(report_dir / 'PRACTICAL_EXAMINATION_REPORT.md', report_dir / 'PRACTICAL_EXAMINATION_REPORT.html')
