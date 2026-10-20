"""Read-off narration, generated from the film's single timing source."""
from pathlib import Path
from html import escape
import json
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

root = Path(__file__).resolve().parents[1]
data = json.loads((root / 'qa/narration.json').read_text(encoding='utf-8'))
for name, file in [('CMUSans', 'cmunss.ttf'), ('CMUSansBold', 'cmunsx.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(root / 'public/fonts' / file)))
pdfmetrics.registerFontFamily('CMUSans', normal='CMUSans', bold='CMUSansBold', italic='CMUSans', boldItalic='CMUSansBold')
ink, grey, accent = HexColor('#25363c'), HexColor('#63747a'), HexColor('#2d716b')
styles = {
    'title': ParagraphStyle('title', fontName='CMUSans', fontSize=29, leading=34, textColor=ink, spaceAfter=18),
    'chapter': ParagraphStyle('chapter', fontName='CMUSans', fontSize=22, leading=27, textColor=ink, spaceAfter=10),
    'meta': ParagraphStyle('meta', fontName='CMUSansBold', fontSize=10, leading=14, textColor=accent, spaceAfter=17),
    'body': ParagraphStyle('body', fontName='CMUSans', fontSize=13, leading=18, textColor=ink, spaceAfter=15),
    'point': ParagraphStyle('point', fontName='CMUSans', fontSize=11.5, leading=16, textColor=ink, leftIndent=11, firstLineIndent=-11, spaceAfter=5),
    'small': ParagraphStyle('small', fontName='CMUSans', fontSize=9.5, leading=13, textColor=grey, spaceAfter=8),
    'label': ParagraphStyle('label', fontName='CMUSansBold', fontSize=9, leading=12, textColor=accent, spaceBefore=9, spaceAfter=9),
}
def plain(text):
    # CMU Sans has no glyphs for these mathematical symbols. Keep the notes
    # readable in the same face while browser diagrams use actual notation.
    return text.translate(str.maketrans({'–':'-', '—':'-', '‑':'-', '−':'-', '∈':'in', '×':'x', '→':'to', '²':'2'}))

def p(text, style='body'):
    return Paragraph(escape(plain(text)), styles[style])
def link(label, url, style='small'):
    return Paragraph(f'<link color="#2d716b" href="{escape(url, quote=True)}">{escape(plain(label))}</link>', styles[style])
def timing(t):
    return f'{int(t)//60}:{int(t)%60:02}'

out = root.parent / 'output/pdf/lunar-mapping-narration.pdf'
out.parent.mkdir(parents=True, exist_ok=True)
doc = SimpleDocTemplate(str(out), pagesize=(612,792), leftMargin=48, rightMargin=48, topMargin=45, bottomMargin=45,
    title='Cooperative lunar mapping - narration and speaking points', author='Afaq Virk, Ian Abcarius, Raiqah Islam')
site = 'https://5801.afaq.mov/prelim'
story = [Spacer(1,26), p('Cooperative lunar mapping','title'), p('Narration and speaking points','chapter'),
    p(f'{timing(data["totalDuration"])} film | 20 October 2026 | CMU Sans Serif','meta'),
    p('The screen shows the current spoken line. Press A to add two read-ahead lines. This document keeps the full narration, optional speaking points, and animation cues together for rehearsal. The next page has clickable chapter timings. The film and this document use the same script.'),
    p('A short lunar-world and packet example establishes the problem. The baseline appears near the beginning. Most of the film explains the learning mechanism, controlled experiment, fallback plan, component comparisons, and evidence needed to interpret the results.'),
    p('All learning and evaluation descriptions are plans. The animations are explanatory demonstrations, not trained policies or experimental results. The main experiment follows the proposal. The external IR2 adaptation is labelled as a candidate to assess, not an implemented method or an approved replacement baseline.'),
    Spacer(1,5), p('Playback','chapter'),
    p('Click anywhere or press Space to pause or resume. C hides or shows captions; A enables read-ahead. Left/right arrows seek five seconds. Shift plus an arrow changes chapter. N advances to the next action cue. Home returns to the opening; End opens evaluation. F or a double-click opens fullscreen. Timing links support an offset, for example #baseline@20.'),
    p(f'The narration averages about {round(sum(len(c["script"].split()) for c in data["chapters"])/data["totalDuration"]*60)} words per minute. Rehearse the handoffs and pause whenever a visual needs more time. Read the narration aloud as you follow the film.','small'),
    PageBreak(), p('Chapter timings','title')]
rows=[]
for c in data['chapters']:
    rows.append([link(c['timing'], f'{site}#{c["id"]}'), p(c['title'],'small')])
table=Table(rows,colWidths=[100,416],hAlign='LEFT')
table.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),1),('BOTTOMPADDING',(0,0),(-1,-1),1)]))
story += [table]
for c in data['chapters']:
    story += [PageBreak(), p(c['title'],'chapter'), link(c['timing'], f'{site}#{c["id"]}','meta'), p(c['script']),
        p('Optional speaking points','label')]
    story += [p('- '+point,'point') for point in c['points']]
    story += [Spacer(1,8),p('Animation cue','label'),p(c['cue'],'small')]
    if c.get('refs'):
        names=', '.join(data['references'][ref]['label'] for ref in c['refs'])
        story += [p('Source: '+names,'small')]

story += [PageBreak(),p('Demonstration notes','title'),
    p('The main world assembly starts with a 16 by 16 grid, a corner lander, and three outward-facing rovers. Some rule shots reposition the vehicles to make one situation visible. These are separate explanatory excerpts, not a single research rollout. Other rovers are hidden in isolated movement and sensing close-ups for clarity.'),
    p('The relay uses the proposal\'s 12 by 8 example. It begins after Rover 1 has already uploaded its own older records. This lets its next lander packet include records newly received from Rover 2. The simulator still uses fixed oldest-first queues, end-of-step delivery, and next-step forwarding.'),
    p('A point of interest can be observed without crossing it. Its first correct arrival at the lander earns ordinary tile coverage; a duplicate earns none. The four shared starting tiles remain excluded from scored coverage.'),
    p('The agent-view excerpt hides unknown terrain and unseen peers. A received record can fill a tile the rover has not seen itself. Contact eligibility does not reveal a hidden peer\'s position; packet effects in that view enter or leave the local view without exposing that position.'),
    p('Coverage traces are illustrative shapes. They contain no measured policy results. Final figures will come from the held-out evaluation described in the script.'),
    PageBreak(),p('Open team decisions','title')]
decisions = [
    ('Map condition and radio range', 'The proposal\'s 20% condition can fail when radio range increases on fixed layouts. Decide how the condition is applied and report the changed fraction; do not silently regenerate a more convenient test set.'),
    ('Long sends', 'A busy sender must continue its locked packet instead of selecting another action. Clarify that exception to the per-step action wording.'),
    ('Simultaneous arrival', 'Define provenance when direct and relayed copies first arrive together. Keep this analysis choice separate from coverage, which counts the coordinate once.'),
    ('Scripted reporting backlog', 'Define the trigger backlog separately from the actual oldest-first lander queue after a peer handoff. State return timing and when uploading stops.'),
    ('Initially shared cells', 'The proposal does not explicitly exclude the four shared starting records from packets or thresholds. The demonstration follows the literal unsent-history rule and includes them; they never count toward scored coverage.'),
    ('Compute budget', 'Twenty million environment steps covers two conditions times five runs times two million steps. Extra ablations, pilots, and retraining need a separate prioritised budget.'),
    ('Coverage versus speed', 'The beta-weighted objective permits a trade between final coverage and early delivery. Decide whether that is intended; do not describe it as strictly coverage-first.'),
]
for title,body in decisions:
    story += [KeepTogether([p(title,'label'),p(body,'small')])]
story += [PageBreak(),p('Sources and images','title'),p('The project proposal is the main source for the rules and experiment plan. Related work motivates the project; the film does not claim that learned communication or cooperative exploration is new.','small')]
for ref in data['references'].values():
    story += [KeepTogether([p(ref['label'],'label'),link(ref['url'],ref['url'])])]
story += [PageBreak(),p('Image credits','title')]
for title,url,credit in [
    ('Tycho crater oblique view','https://science.nasa.gov/resource/tycho-crater-oblique-view/','NASA/Goddard/Arizona State University. Lunar Reconnaissance Orbiter image.'),
    ('Apollo 17 surface photograph AS17-145-22162','https://images.nasa.gov/details/as17-145-22162','NASA/JSC. Apollo 17 photograph at Taurus-Littrow.'),
    ('CADRE rovers and hardware in a JPL clean room, PIA26346','https://www.jpl.nasa.gov/images/pia26346-cadre-rovers-hardware-in-jpl-clean-room/','NASA/JPL-Caltech. Flight hardware photographed on Earth; this is not a photograph of CADRE on the Moon.'),
]:
    story += [p(title,'label'),p(credit,'small'),link(url,url)]
story += [p('Lunar regolith material','label'),p('AI-generated with the built-in image generation tool for this explainer. Prompt: a seamless top-down neutral-grey lunar-regolith material, dominated by fine dust and sparse angular grit, with even diffuse lighting, no horizon, vehicles, grid, text, footprints, large rocks, or large craters. The complete prompt and asset paths are recorded in presentation/ASSETS.md.','small'),
    p('3D models and visual interpretation','label'),p('Rover and lander models, shaders, camera moves, and overlays are original code for the rule demonstration. They illustrate the proposal and are not engineering models of NASA hardware. CMU Sans Serif is bundled with its font licence.','small')]

def footer(c,d):
    c.setStrokeColor(HexColor('#d5dfdb'));c.setLineWidth(.5);c.line(48,34,564,34)
    c.setFont('CMUSans',8);c.setFillColor(grey);c.drawString(48,22,'Cooperative lunar mapping | narration');c.drawRightString(564,22,str(d.page))
doc.build(story,onFirstPage=footer,onLaterPages=footer)
print(out)
