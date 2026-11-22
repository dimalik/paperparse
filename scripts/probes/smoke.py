import sys, json
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from llm_probe import render_page, chat, image_part

pdf, page, think = sys.argv[1], int(sys.argv[2]), sys.argv[3] == "1"
png, size = render_page(pdf, page)
prompt = ("Transcribe this page of an academic paper into Markdown, exactly and completely. "
          "Use # headings, LaTeX for math ($...$), Markdown tables for tables, and for each figure write "
          "[FIGURE: caption]. Put footnotes at the end as [^n]: text. Do not summarize or omit anything.")
r = chat([{"role": "user", "content": [image_part(png), {"type": "text", "text": prompt}]}], think=think)
print(f"size={size} secs={r['secs']:.1f} finish={r['finish']} usage={r['usage']}")
print("timings:", {k: round(v, 1) for k, v in r["timings"].items() if isinstance(v, (int, float))})
print("REASONING chars:", len(r["reasoning"]))
print(r["content"])
