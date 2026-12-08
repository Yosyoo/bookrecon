"""Assemble a local route-review report from saved, non-billable diagnostics."""

from __future__ import annotations

import html
import json
from pathlib import Path


def main():
    root = Path("results/audits/route-audit")
    audit = json.loads((root / "route-audit.json").read_text())
    contract = json.loads((root / "g-contract/results.json").read_text())
    fraction = json.loads((root / "g-contract/fraction-optical-styles/results.json").read_text())
    facts, measurements = audit["current_facts"], contract["results"]
    escape = html.escape
    rows = []
    for name in ["math", "social"]:
        item = facts[name]
        rows.append(
            f"<tr><th>{'数学第20页' if name == 'math' else '社科第12页'}</th>"
            f"<td>{len(item['confirmed_lines'])}</td><td>{item['unconfirmed_lines']}</td>"
            f"<td>{item['constrained_plain_characters']}</td>"
            f"<td>{item['extractable_plain_characters']}</td></tr>"
        )
    fraction_rows = []
    for item in fraction["candidates"]:
        digits = item["digits"]
        sizes = " / ".join(f"{digits[d]['actual_pdf_font_size_bp']:.3f}" for d in ["5", "7", "0"])
        ink = " / ".join(str(digits[d]["poppler600dpi_ink_height_px"]) for d in ["5", "7", "0"])
        fraction_rows.append(
            f"<tr><th>{escape(item['style'])}</th><td>{sizes} bp</td><td>{ink} px</td></tr>"
        )
    conditions = "".join(
        f"<tr><th>{escape(item['condition'])}</th>"
        f"<td>{escape(item.get('content', ''))}</td>"
        f"<td>{escape(item.get('purpose') or item.get('if_it_fails') or item.get('if_R1_passes_but_it_fails') or item.get('if_R2_passes_but_it_fails', ''))}</td></tr>"
        for item in audit["falsification_matrix"]
    )
    document = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>路线复审：识别、结构与排版</title>
<style>body{{margin:0;background:#f4f3ef;color:#242c30;font:16px/1.75 system-ui,sans-serif}}main{{max-width:1120px;margin:auto;padding:32px 24px}}h1{{font-size:32px;line-height:1.4}}section{{background:white;border:1px solid #ddd;padding:24px;margin:24px 0}}h2{{font-size:22px}}.status{{padding:16px;border-left:4px solid #a16d21;background:#fff0cf}}img{{max-width:100%;height:auto;background:white}}table{{border-collapse:collapse;width:100%}}th,td{{padding:12px;text-align:left;border-bottom:1px solid #d9ddda;vertical-align:top}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f3f0;padding:14px}}a{{color:#07655e}}.scroll{{overflow:auto}}.small{{font-size:14px;color:#4b5457}}.pair{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}@media(max-width:760px){{.pair{{grid-template-columns:1fr}}main{{padding:16px}}section{{padding:16px}}}}</style>
<main><h1>路线复审：先建立原书结构，再验证行内重建</h1>
<p class="status">现有v1尚未证明原书保真还原。此次重新核查真实原图与缓存，并做本地排版契约反例；新增远端OCR/VLM调用为0。候选数据、工程测试和提取一致性均不能代替原书内容或视觉验收。</p>
<section><h2>真实失败区域：同一物理行的分数没有进入可重建结构</h2>
<p>数学教材第20页原图前缀“例如，[5/7]=0，[√2]=1，”。DeepSeek缓存包含分数语义，本地检测却跳过分数，当前IR把前后文字当作两条行对象。当前PDF中这个ROI的可见文字对象数为0，由原图保留覆盖。</p>
<figure><img src="original-inline-4x.png" alt="原书真实行内分数与根号，四倍放大"><figcaption>原图。分数的分子、分母、同行0墨迹高度约28／27／27像素。</figcaption></figure>
<details><summary>查看原像素字位草稿与当前输出</summary><img src="original-inline-annotated.png" alt="原像素字位草稿"><img src="current-output-inline.png" alt="当前输出中的同一局部"><p class="small">18组字位来自assistant目视草稿，尚非独立人工真值；当前局部仍为原图，不作为文字/公式重建成功。</p></details>
<p><a href="inline-reference.json">结构与字位草稿JSON</a> · <a href="route-audit.json">来源与验收审计JSON</a></p></section>
<section><h2>排版接口反例：相同内容会因语义切分而改变宽度</h2>
<table><thead><tr><th>控制实验</th><th>真实PDF度量</th><th>说明</th></tr></thead><tbody>
<tr><td>AV同字体，一段与两段</td><td>差{measurements["latin_kerning_lost_by_raw_semantic_split_bp"]:.6f} bp</td><td>原字符、字体与样式不变，分段却丢掉字偶间距。</td></tr>
<tr><td>的定义域同字体、同tracking</td><td>拆段变化{measurements["known_source_cjk_tracking_lost_by_raw_split_bp"]:.6f} bp；合并控制差{measurements["known_source_coalesced_shape_span_width_difference_bp"]:.6f}</td><td>语义atom与连续字体塑形span必须分离。</td></tr>
<tr><td>中数间距参数0→0.5</td><td>数学边界变化{measurements["math_boundary_spacing_change_bp"]:.6f} bp；普通拉丁对照变化{measurements["latin_boundary_spacing_change_bp"]:.6f} bp</td><td>当前参数未控制中数边界，需明确glue及测量契约。</td></tr></tbody></table>
<p><a href="g-contract/results.json">度量JSON</a> · <a href="../../../scripts/audits/run_contract_experiment.py">实验脚本</a> · <a href="g-contract/spacing-0/reconstructed.pdf">真实试排PDF</a></p>
<p class="small">这是排版契约控制实验，AV与“定义域D结束”为诊断字符串，不是原书重建结果。已知原书短语仅用于确认语义切分问题。</p></section>
<section><h2>公式内容相同，光学排版仍可能不对</h2>
<p>固定同一数学字体、同一10bp字号和同一LaTeX，只切换textstyle／displaystyle。</p>
<table><thead><tr><th>候选</th><th>5／7／0 实际PDF字号</th><th>600dpi独立墨迹高度</th></tr></thead><tbody>{"".join(fraction_rows)}</tbody></table>
<p>原图比例更支持分子分母与0使用同等光学字号的候选；这不证明原字体或整体参数已恢复。行内放置与数学光学样式应分别建模。</p>
<p><a href="g-contract/fraction-optical-styles/results.json">分数实验JSON</a> · <a href="g-contract/fraction-optical-styles/reconstructed.pdf">两种样式的真实PDF</a> · <a href="../../../scripts/audits/run_fraction_optical_experiment.py">实验脚本</a></p></section>
<section><h2>现有比例的分母边界</h2>
<table><thead><tr><th>样页</th><th>已确认行</th><th>未确认行</th><th>IR内非数学字符</th><th>可提取字符</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
<p>唯一确认行为“例6 函数”标签，4个非空白字符。漏识别且未进入IR的内容不在字符分母中，数学结构也不在这个字符准确率中；因此100%仅是相对当前约束的提取一致性。</p></section>
<section><h2>下一验证的四个条件</h2><p>先固定这一条真实局部，逐层撤去核验信息；评分ROI禁止用裁剪代替重建。</p>
<div class="scroll"><table><thead><tr><th>条件</th><th>内容来源</th><th>如何解释</th></tr></thead><tbody>{conditions}</tbody></table></div>
<p class="status">R1—R3的真实ROI恢复尚未执行或验收；此报告提供的是诊断证据、开发基准草稿和变更要求。新候选结构图与行内g接口仍需实现。</p>
<p><a href="g-contract/proposed-ir-g-interface.json">新IR与g接口草案（未实现）</a> · <a href="route-audit.md">验收审计说明</a></p></section>
</main></html>"""
    (root / "index.html").write_text(document, encoding="utf-8")
    print(root / "index.html")


if __name__ == "__main__":
    main()
