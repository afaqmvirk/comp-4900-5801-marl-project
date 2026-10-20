from pathlib import Path
import json
from html import escape
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, KeepTogether, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_LEFT

root = Path(__file__).resolve().parents[1]
data = json.loads((root / 'qa/narration.json').read_text(encoding='utf-8'))
fonts = root / 'public/fonts'
for name, file in [('CMU', 'cmunrm.ttf'), ('CMUBold', 'cmunbx.ttf'), ('CMUSans', 'cmunss.ttf'), ('CMUSansBold', 'cmunsx.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
pdfmetrics.registerFontFamily('CMU', normal='CMU', bold='CMUBold', italic='CMU', boldItalic='CMUBold')
pdfmetrics.registerFontFamily('CMUSans', normal='CMUSans', bold='CMUSansBold', italic='CMUSans', boldItalic='CMUSansBold')
ink = HexColor('#34484c'); grey = HexColor('#738071'); teal = HexColor('#438b88')
styles = {
    'title': ParagraphStyle('title', fontName='CMU', fontSize=30, leading=34, textColor=ink, spaceAfter=18),
    'chapter': ParagraphStyle('chapter', fontName='CMU', fontSize=18, leading=22, textColor=ink, spaceAfter=6),
    'meta': ParagraphStyle('meta', fontName='CMUSans', fontSize=9, leading=12, textColor=teal, spaceAfter=10),
    'body': ParagraphStyle('body', fontName='CMU', fontSize=11.5, leading=15, textColor=ink, spaceAfter=10),
    'point': ParagraphStyle('point', fontName='CMUSans', fontSize=9.2, leading=12, textColor=ink, leftIndent=10, firstLineIndent=-10, spaceAfter=4),
    'small': ParagraphStyle('small', fontName='CMUSans', fontSize=8.3, leading=11, textColor=grey, spaceAfter=7),
    'label': ParagraphStyle('label', fontName='CMUSansBold', fontSize=8.3, leading=11, textColor=grey, spaceBefore=3, spaceAfter=6),
}
def p(text, style='body'):
    # Use ordinary hyphens in the read-off copy.
    text = text.replace('–','-').replace('—','-').replace('‑','-')
    return Paragraph(escape(text), styles[style])

out = root.parent / 'output/pdf/lunar-mapping-narration.pdf'
out.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(out), pagesize=(612,792), rightMargin=52, leftMargin=52, topMargin=43, bottomMargin=43,
    title='Cooperative lunar mapping - narration and speaking points', author='Afaq Virk, Ian Abcarius, Raiqah Islam')
story = [Spacer(1,36), p('Cooperative lunar mapping','title'), p('Narration and speaking points','chapter'),
    p('19:40 web explainer | 20 October 2026','meta'),
    p('The timestamps match the web player. Read the script, or use the speaking points directly beneath it. Brief pauses leave room for the rover animation. The same short rule replay repeats within a chapter so it remains visible while you explain.'),
    p('The rover motion is a deterministic demonstration of the proposal rules. It is not a trained policy or an experimental result. The renderer shows an observer view of the world, while the proposed agents act from local observations.'),
    p('Some close views show one rover to explain one rule. They are excerpts, not a change to the three-rover task. The relay uses the proposal\'s 12 by 8 example. It begins after R1 has already uploaded its own older records so the next packet can show forwarding.'),
    p('The script follows the current proposal. Open protocol and experiment decisions are collected at the end, without silently changing the proposal.'),
    Spacer(1,20), p('Playback','chapter'),
    p('The web animation plays automatically without visible controls. Play/pause: Space. Seek: left/right arrows. Previous/next chapter: Shift plus an arrow. Fullscreen: F. Click a timestamp in this PDF index to open that chapter.'),
    Spacer(1,15), p('Suggested division','chapter'),
    p('Ian: the environment, movement, sensing, and communication rules. Afaq: the research question, reward, learning, and training plan. Raiqah: baselines, comparison, evaluation, and analysis. Adjust the handoffs for your rehearsal.'),
    PageBreak(), p('Chapter timings','title')]
site = 'https://5801.afaq.mov/prelim'
rows = [[Paragraph(f'<link href="{site}#{c["id"]}">{c["timing"]}</link>',styles['small']), p(c['title'],'small')] for c in data['chapters']]
table = Table(rows, colWidths=[95, 410], hAlign='LEFT')
table.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),1),('BOTTOMPADDING',(0,0),(-1,-1),1)]))
story += [table, PageBreak()]
for i,c in enumerate(data['chapters']):
    block = [p(c['title'],'chapter'), p(c['timing'],'meta'), p(c['script']), p('Speaking points','label')]
    block += [p('- '+point,'point') for point in c['points']]
    block += [Spacer(1,4), p('Animation: '+c['cue'],'small'), Spacer(1,22)]
    story.append(KeepTogether(block))
    # Two complete chapters per page keeps timestamps easy to find while speaking.
    if i % 2 == 1 and i < len(data['chapters'])-1: story.append(PageBreak())
story += [PageBreak(),p('Open team decisions','title')]
for c in data['chapters']:
    if c.get('caveat'): story += [p(c['title'],'chapter'),p(c['caveat']),Spacer(1,9)]
story += [p('Initially shared records','chapter'),p('The proposal does not explicitly exclude the four initially shared cells from packets or reporting thresholds. The rule simulator includes them under the literal unsent-history rule. They do not count toward scored coverage. Decide this protocol detail before the research implementation.'),
    PageBreak(),p('Sources and related work','title'),p('The main source is the project proposal dated 20 October 2026. The following are the works cited there. They motivate the task and method, without implying that learned exploration or communication is new.')]
for ref in data['references'].values():
    story += [p(ref['label'],'chapter'),Paragraph(f'<link href="{escape(ref["url"],quote=True)}">{escape(ref["url"])}</link>',styles['small']),Spacer(1,12)]
def footer(c, d):
    c.setStrokeColor(HexColor('#d0d6cb')); c.setLineWidth(.5); c.line(52,36,560,36)
    c.setFont('CMUSans',8); c.setFillColor(grey); c.drawString(52,24,'Cooperative lunar mapping - narration'); c.drawRightString(560,24,str(d.page))
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(out)
