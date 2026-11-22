import sys, json
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from llm_probe import render_page, chat, image_part
import pymupdf
pdf, page = sys.argv[1], int(sys.argv[2])
png, (W, H) = render_page(pdf, page)
prompt = ('Locate every figure, table and figure/table caption on this page. Return JSON list: '
          '[{"kind":"figure|table|caption","label":"Figure 2 (left)","bbox_2d":[x1,y1,x2,y2]}]. '
          'For multi-panel figures give one entry per panel.')
r = chat([{"role":"user","content":[image_part(png),{"type":"text","text":prompt}]}])
print(r['content'])
doc = pymupdf.open(pdf); pg = doc[page]
print("page pts", pg.rect, "img px", W, H)
for im in pg.get_images(full=True):
    print("embedded img bbox(pts):", pg.get_image_bbox(im))
