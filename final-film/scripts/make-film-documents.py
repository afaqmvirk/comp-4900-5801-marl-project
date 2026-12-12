"""Final narration script and completed Afaq take reference, from one timeline."""
from pathlib import Path
from html import escape
import json,shutil
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Table,TableStyle,KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
root=Path(__file__).resolve().parents[1];out=root.parent/'output/narrated-edit'
d=json.loads((root/'src/proposal-edit.json').read_text(encoding='utf-8'))
if any(x['status']!='EDITED' for x in d['pieces']):raise ValueError('Final-cut documents require every narration piece to be recorded.')
for name,file in [('CMU','cmunss.ttf'),('CMUBold','cmunsx.ttf')]:pdfmetrics.registerFont(TTFont(name,str(root/'public/fonts'/file)))
pdfmetrics.registerFontFamily('CMU',normal='CMU',bold='CMUBold')
ink=HexColor('#1c333c');muted=HexColor('#63747a');teal=HexColor('#286b67')
styles={
 'title':ParagraphStyle('title',fontName='CMUBold',fontSize=25,leading=30,textColor=ink,spaceAfter=17),
 'chapter':ParagraphStyle('chapter',fontName='CMUBold',fontSize=21,leading=26,textColor=ink,spaceAfter=12),
 'meta':ParagraphStyle('meta',fontName='CMUBold',fontSize=10,leading=14,textColor=teal,spaceAfter=10),
 'body':ParagraphStyle('body',fontName='CMU',fontSize=12,leading=17,textColor=ink,spaceAfter=12),
 'script':ParagraphStyle('script',fontName='CMU',fontSize=11.3,leading=15.5,textColor=ink,spaceAfter=10),
 'scriptDense':ParagraphStyle('scriptDense',fontName='CMU',fontSize=11,leading=15,textColor=ink,spaceAfter=8),
 'scriptMeta':ParagraphStyle('scriptMeta',fontName='CMUBold',fontSize=9.5,leading=13,textColor=teal,spaceAfter=8),
 'record':ParagraphStyle('record',fontName='CMU',fontSize=15,leading=22,textColor=ink,spaceAfter=16),
 'small':ParagraphStyle('small',fontName='CMU',fontSize=9,leading=13,textColor=muted,spaceAfter=8),
}
def plain(s):return s.translate(str.maketrans({'×':'x','→':'->','−':'-','–':'-','—':'-','ₜ':'t','ᵢ':'i','₋':'-','Φ':'Phi','γ':'gamma','Δ':'Delta','α':'alpha','β':'beta','η':'eta','θ':'theta','′':"'",'ᶠ':'f','ˡ':'l','ᵃ':'a'}))
def p(s,kind='body'):return Paragraph(escape(plain(s)),styles[kind])
def time(t):return f'{int(t)//60:02}:{int(t)%60:02}'
def span(a,b):return f'{time(a)} - {time(b)}'

def source_note(piece):
 segments=piece.get('sourceSegments',[[piece['in'],piece['out']]])
 return f'{len(segments)} source cuts; see EDL' if len(segments)>1 else 'source '+span(*segments[0])
def footer(canvas,doc):
 canvas.setStrokeColor(HexColor('#cedbd7'));canvas.line(46,34,566,34);canvas.setFont('CMU',8);canvas.setFillColor(muted);canvas.drawString(46,22,'Lunar mapping | proposal-aligned narration');canvas.drawRightString(566,22,str(doc.page))
def write(file,story,title):
 SimpleDocTemplate(str(file),pagesize=(612,792),leftMargin=46,rightMargin=46,topMargin=44,bottomMargin=46,title=title,author='Afaq Virk, Ian Abcarius, Raiqah Islam').build(story,onFirstPage=footer,onLaterPages=footer)
recordings=[x for x in d['pieces'] if x['source']=='Afaq']
source_recordings=[x for x in d['pieces'] if x['source']!='Afaq']
ian_recordings=[x for x in d['pieces'] if x['source']=='A']
intro=[p('Lunar mapping','title'),p('Complete narration and edit script','chapter'),p(f'{time(d["totalDuration"])} final cut | {len(d["chapters"])} chapters','meta'),p('Source of truth: proposal.pdf fetched from codex/lunar-mapping-proposal at the commit below. Motivation, setup, rover movement, private maps and communication receive the most time. Method and evaluation are condensed; the coverage appendix identifies details retained only in the written proposal.'),p('Proposal commit: '+d['proposalCommit'],'small'),p('Team responsibilities, course weeks 7-12 and the decision checkpoint are omitted at the user\'s request. A conclusion replaces the logistics section. The source proposal is unchanged.'),p('Ian is the speaker in Recording A, the opening recording. Recording B remains unidentified. Afaq\'s supplied Recording.m4a fills the remaining rules and research framing. The final script below follows the recorded speech, rather than the earlier planned wording.'),p(f'The two original recordings provide {time(sum(x["duration"] for x in source_recordings))}, including {time(sum(x["duration"] for x in ian_recordings))} from Ian. Afaq contributes {time(sum(x["duration"] for x in recordings))} across {len(recordings)} edited takes. All narration is recorded. About {round(d.get("pauseSecondsRemoved",0))} seconds of measured internal pauses were removed without speeding up voices. Captions and action cues use actual source-word times remapped through those cuts.'),p('The opening stages moving exploration and map handoffs. Later views show private knowledge growing and reaching the lander. The conclusion brings those views together around the proposed research question. The demonstrations illustrate the proposed study; they are not learned policies or experimental results.'),p('Playback','chapter'),p('Click or Space starts and pauses audio and animation together. Left/right seeks five seconds; Shift plus arrows changes chapter. Captions are visible by default and burned into the MP4. In the browser, C toggles them, A adds read-ahead, F opens fullscreen and N advances to an action cue. The companion Afaq edited-takes PDF is a completed reference sheet.','small'),PageBreak(),p('Chapter timings','title')]
rows=[]
for c in d['chapters']:rows.append([p(span(c['start'],c['end']),'small'),p(c['title'],'small'),p('PDF '+c['pages'],'small')])
table=Table(rows,colWidths=[90,355,70]);table.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),2)]));intro.append(table)
story=intro[:];text=['LUNAR MAPPING - COMPLETE EDIT SCRIPT','Proposal commit: '+d['proposalCommit'],'Proposal PDF SHA256: '+d['proposalSHA256'],'Final runtime: '+time(d['totalDuration']),'All narration is recorded; source speech is not time-stretched.','Measured internal pauses removed: '+str(d.get('pauseSecondsRemoved',0))+' seconds. Actual source-word times are remapped through the cuts.','Scope: motivation, setup and interaction rules are foregrounded; method and evaluation are condensed. Detailed coverage and omissions are documented in the companion PDF and coverage audit.','Removed at the user\'s request: team responsibilities, course weeks 7-12 and the decision checkpoint. The film ends with a conclusion.','']
for c in d['chapters']:
 story += [PageBreak(),p(c['title'],'chapter'),p(span(c['start'],c['end'])+' | Proposal pages '+c['pages'],'meta')]
 text += ['='*72,c['title'],span(c['start'],c['end'])+' | Proposal pages '+c['pages'],'']
 for x in [x for x in d['pieces'] if x['chapter']==c['id']]:
  speaker={'A':'Ian (Recording A)','B':'Recording B (speaker unconfirmed)','Afaq':'Afaq (Recording.m4a)'}[x['source']]
  label=f'{speaker} | {x["id"]} | {source_note(x)}'
  story += [KeepTogether([p(span(x['start'],x['end'])+' | '+label,'scriptMeta' if c['id']=='setup' else 'meta'),p(x['text'],'scriptDense' if c['id']=='setup' else 'script')])]
  text += [span(x['start'],x['end'])+' | '+label,x['text'],'']
 if c['beats']:story += [p('Visual cues','meta')]+[p('At "'+b['fragment']+'": '+b['title'],'small') for b in c['beats']]
 if c['note']:story += [p('Editor note: '+c['note'],'small')]
story += [PageBreak(),p('Proposal coverage and edit decisions','title')]
story += [p('This is an editorial coverage map, not a claim that every proposal subsection is spoken in full. The shorter method and evaluation sections preserve the central comparison. Detailed formulae, architecture, diagnostics, fallback options and complete experiment tables remain in the source PDF.'),p('Chapter IDs below match the timeline manifest and edit-decision lists. Source page references appear beside each chapter and in its script.','small')]
coverage=[
 ('1. Motivation and significance','motivation, question, conclusion','Spoken motivation, reporting cost and credit-assignment question; the conclusion returns to discoveries reaching one usable lander map.'),
 ('2.1 World','setup','Spoken setup and illustrative world views; the clear 3 x 3 lander area is shown in a visual callout. The full initial-parameter table remains in the proposal.'),
 ('2.2 Observations and internal map','occlusion, private-map','Spoken field of view, occlusion, persistent private knowledge and local observation limits, paired with rover and map demonstrations.'),
 ('2.3 Actions and transitions','forward, occlusion, relay','Spoken movement, blocking, clear-line radio, complete-map sends and forwarding timing, paired with rule demonstrations.'),
 ('3. Agent goal and reward','question, relay, learning','Concise spoken account of lander delivery, reward terms and contributor credit. Exact reward equations and counterfactual definition remain in the proposal.'),
 ('4. Baseline environment, goal, and algorithm','learning, evaluation','Spoken summary of the matched flat-reward baseline and further comparisons; a visual callout confirms that peer communication remains enabled in the main baseline. Full specifications remain in the proposal.'),
 ('5.1 Method','learning','Condensed spoken account of MAPPO, local actors, the training critic, difference rewards and potential shaping. Detailed architecture and optimisation remain in the proposal.'),
 ('5.2 Backup plans','evaluation','The spoken edit summarises simplifying the world, automatic-send warm starts and planner support. The full six-case contingency table remains in the proposal.'),
 ('6.1 Metrics and protocol','evaluation','Concise spoken evaluation protocol and completion-time comparison. The complete metric table and generalisation settings remain in the proposal.'),
 ('6.2 Showing that the method works','evaluation, conclusion','Spoken comparison and message-use test. Detailed behavioural diagnostics, baseline predictions and the negative-outcome response remain in the proposal.'),
 ('6.3 Are all components necessary?','learning, evaluation','The spoken edit mentions testing reward terms separately. The six-variant table and full 2 x 2 study remain in the proposal.'),
 ('7. Team responsibilities and timeline','Omitted at user request','Team responsibilities, course weeks 7-12 and the decision checkpoint are removed from this presentation. A new conclusion replaces them.'),
]
for section,ids,decision in coverage:story += [KeepTogether([p(section,'meta'),p('Chapters: '+ids,'small'),p(decision,'small')])]
story += [PageBreak(),p('Source and technical notes','title'),p('Proposal PDF SHA256: '+d['proposalSHA256'],'small'),p('Ian (Recording A): '+d['sources']['A']['file'],'small'),p('Recording B (speaker unconfirmed): '+d['sources']['B']['file'],'small'),p('Afaq: '+d['sources']['Afaq']['file'],'small'),p('The supplied video tracks contain black frames. Their speech is used with rebuilt visuals. The original files remain intact. The JSON edit list retains original source selections, retained audio spans and measured pause cuts; the CSV lists each piece. Actual word timestamps are remapped through those edits, with every retained span played at natural speed. The turn sentence was cross-checked independently to correct a transcription omission of the word rover. The restart near 02:15 in the previous cut is replaced with the verified clean second take.'),p('The current PDF supersedes the older inconsistency log and the previous 16-by-16 / limited-packet film. This cut uses a 64-by-64 initial experiment, unrestricted-distance clear-line radio, entire-map sends, no wait policy action, occupied-at-start movement blocking, extra POI reward, and the new reward-design baseline. Visual callouts cover the clear 3 x 3 lander area and peer-enabled main baseline.'),p('The explicit 12-by-8 and 16-by-16 views are labelled illustrative rule close-ups. They do not redefine the full experiment size. Decorative rover rendering is not a NASA engineering model. The real CADRE photograph is hardware on Earth, not on the Moon.'),p('Implementation questions remain questions: the precise counterfactual for redundant observation and relay routes, the scale factor and combination details of the potential, and inputs for variable-size team transfer need validation. The narration follows the proposal without inventing extra settled requirements. Its credit example explains the intent and does not claim a tag count proves an exact counterfactual.'),p('The proposal cites CADRE; the MARL textbook and communication survey; Agogino and Tumer on multi-rover reward analysis; Devlin and Kudenko on multi-agent potential shaping; Devlin et al. on combining shaping and difference rewards; and Yu et al. on MAPPO. Full citations are in the source proposal.'),p('Photo credits: NASA/JPL-Caltech CADRE hardware, PIA26346; NASA/JSC Apollo 17 surface image AS17-145-22162. The lunar material was generated for the earlier explainer; full asset credits and prompt are in presentation/ASSETS.md.','small')]
write(out/'complete-script.pdf',story,'Lunar mapping - complete edit script')
(out/'complete-script.txt').write_text('\n'.join(text),encoding='utf-8')
sheet=[p('Afaq edited takes','title'),p(f'{len(recordings)} completed takes | {time(sum(x["duration"] for x in recordings))} in the final cut','meta'),p('This reference lists the speech retained from the supplied Recording.m4a. Every supplied Afaq take is integrated in the finished film. The text follows the recorded speech; earlier planned wording is not substituted.'),p('Times below refer to the final presentation. Each take also identifies its original source selection; multi-part selections are listed in full in edit-decision-list.json. Measured pauses are trimmed at natural voice speed, and actual word times drive the captions and visuals.'),p('Take list','chapter')]

take_rows=[]
labels=[p(x['id']+' | '+time(x['start'])+' | '+f'{x["duration"]:.1f}s','small') for x in recordings]
half=(len(labels)+1)//2
for i in range(half):take_rows.append([labels[i],labels[i+half] if i+half<len(labels) else ''])
take_table=Table(take_rows,colWidths=[260,260]);take_table.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0)]));sheet.append(take_table)
for x in recordings:
 c=next(c for c in d['chapters'] if c['id']==x['chapter'])
 sheet += [PageBreak(),p(c['title'],'chapter'),p(x['id']+' | '+span(x['start'],x['end'])+' | '+f'{x["duration"]:.1f} seconds','meta'),p(source_note(x),'small'),p(x['text'],'record')]
write(out/'afaq-recording-sheet.pdf',sheet,'Afaq - edited takes')
shutil.copy2(out/'complete-script.pdf',root/'public/narration.pdf')
shutil.copy2(out/'afaq-recording-sheet.pdf',root/'public/afaq-recording-sheet.pdf')
audit=['SOURCE-OF-TRUTH AUDIT',d['proposalCommit'],d['proposalSHA256'],'']
audit += [s+' | '+ids+' | '+decision for s,ids,decision in coverage]
audit += ['','Editorial scope: setup, movement, memory and communication are foregrounded. Method and evaluation are deliberately condensed; their complete equations, tables and contingencies remain in the proposal.','Removed at the user\'s request: team responsibilities, course weeks 7-12 and the decision checkpoint. A conclusion replaces these sections.','Removed as outtakes or superseded claims: false starts, spoken editing comments, unnecessary repeats, radio distance limits, sixteen-record packet queues, multi-step sends, wait actions, following chains/cycles, old same-POI-credit statements, old recurrent-only architecture, old 20M step budget, open/hazard test split and 20% map condition, old final-coverage primary outcome, and the old peer-disabled main baseline.','Retained correct passages from Ian (Recording A) and the unconfirmed speaker in Recording B at natural speed; short edge fades and loudness matching are applied.', 'The restart near 02:15 in the previous cut is replaced with the verified clean second take.', 'Captions are visible by default in browser playback and burned into the exported MP4.','Every supplied Afaq take from Recording.m4a is integrated in the final cut.', 'Measured internal pauses removed: '+str(d.get('pauseSecondsRemoved',0))+' seconds. Retained speech is not time-stretched; source words are remapped through the cuts.', 'Visual callouts cover the clear 3 x 3 lander area and peer-enabled main baseline.','The PDF was not edited. Its instructor-approval statement is presentation content, not an instruction to the assistant.','The stale proposal-inconsistencies.txt and workspace proposal.tex are not used as authority for this cut.']
(out/'proposal-coverage-audit.txt').write_text('\n'.join(audit),encoding='utf-8')
print(out/'complete-script.pdf');print(out/'afaq-recording-sheet.pdf')
