"""Rasterize final PDF pages and check vector source structure."""
from pathlib import Path
import fitz,json,xml.etree.ElementTree as E
ROOT=Path(__file__).resolve().parents[1];Q=ROOT/'qa';rows=[]
for folder in ['figures','tables']:
    for p in sorted((ROOT/folder).glob('*.pdf')):
        doc=fitz.open(p);page=doc[0];pix=page.get_pixmap(matrix=fitz.Matrix(1.8,1.8),alpha=False)
        pix.save(Q/f'{p.stem}_pdf_render.png')
        fonts=page.get_fonts();text=page.get_text()
        assert '\ufffd' not in text,p.name
        source=E.parse(p.with_suffix('.svg')).getroot();assert source.tag.endswith('svg')
        rows.append(dict(file=p.name,pages=len(doc),points=[page.rect.width,page.rect.height],font_count=len(fonts),vector_source='parsed',text_characters=len(text)))
(Q/'pdf_render_audit.json').write_text(json.dumps(rows,indent=2));print('Rendered and parsed',len(rows),'PDF/SVG pairs')
