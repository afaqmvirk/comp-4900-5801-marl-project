# A visual-first 5–8 minute edit. Reuse correct speech; record only revised rules,
# concise research framing and a new conclusion. No team or course logistics.
# The long-recording ASR collapsed a false start into the word "us". Keep
# the complete second take, and use its independently checked word times so
# captions and the rover reveal follow the speech that actually remains.
_clean_colours=[
 (326.19,326.31,'The'),(326.85,327.22,'different'),
 (327.22,327.56,'colors'),(327.56,328.02,'help'),
 (328.02,328.26,'us'),(328.26,328.58,'tell'),
 (328.58,328.78,'them'),(328.78,329.18,'apart,'),
]
SOURCES['B']['words']=sorted(
 [w for w in SOURCES['B']['words'] if not 324.5<=w['start']<329.4]
 +[{'start':start,'end':end,'word':word} for start,end,word in _clean_colours],
 key=lambda w:w['start'])
chapter('motivation','Why discoveries have to get home','motivation','1',[
 take('A',.27,24.76)])
chapter('question','Return or relay?','relay','1',[
 quote('B','A ridge or a cluster of rocks','that can relay it'),
 take('A',71.16,84.84),
 quote('A','Every report takes time','could have spent exploring'),
 say("That creates a credit-assignment problem: one rover discovers a cell, but another might deliver it much later. We want learning to recognise both contributions.")])
chapter('setup','Build the rover world','surface','1-2',[
 say("Our initial experiment is sixty-four by sixty-four. Every episode has a new map and a randomly placed lander with a clear three by three neighbourhood. We reject maps with unreachable ground or cells no rover could ever see. The lander and starting cells are already known and excluded from the target."),
 quote('B','Each mission can last','on the same clock'),
 take('A',332.03,336.61),take('A',319.51,323.29),
 take('A',337.47,345.57),
 take('A',358.71,366.39),
 quote('B','Next well add points of interest','reporting any other tile'),
 take('A',400.57,409.29),
 quote('B','The different colors help us tell them apart','relay information from another rover'),
 quote('B','Everyone knows the landers starting tile','shared by a teammate'),
 quote('B','Each rover knows its exact position','tiles that are visible to it')])
chapters[-1].update(shots=[{'fragment':'Next lets add some hazards','scene':'hazards'},{'fragment':'Next well add points','scene':'points'},{'fragment':'Now lets add the lander','scene':'lander'},{'fragment':'The different colors','scene':'rovers'}],callouts=[{'fragment':'Our initial experiment','text':'64 × 64'},{'fragment':'randomly placed lander','text':'Clear 3 × 3 lander neighbourhood'},{'fragment':'Each mission','text':'3 rovers · 512 steps'},{'fragment':'Next lets add some hazards','text':'Hazards'},{'fragment':'Next well add points','text':'Points of interest'},{'fragment':'Now lets add the lander','text':'Mission map'},{'fragment':'The different colors','text':'Three identical rovers'}])
chapter('forward','Movement has a cost','forward','2',[
 quote('B','Every forward action moves them','unless something blocks the way'),
 quote('B','Rovers can also change direction','without changing its position'),
 say("All three rovers act simultaneously. A failed move still costs a step. Edges, hazards, the lander, competing destinations, and cells occupied at the start block movement. Swaps and following into a just-vacated cell fail too.")])
chapter('occlusion','What a rover can see','occlusion','2',[
 take('B',792.80,799.91),take('B',844.36,863.42),take('B',864.42,874.44),
 say("It also sees its own cell. Radio uses the same clear-line rule, without any distance limit or dependence on heading. Rover bodies block neither sight nor radio.")])
chapter('private-map','What it remembers','private-map','2',[
 take('B',960.56,977.66),take('A',573.32,592.95),take('B',1263.00,1275.67),
 say("The rover also sees recipient link bits and an unsent-to-lander mask. With no lander acknowledgements, that mask cannot confirm what teammates have already delivered.")])
chapters[-1]['memoryLayout']='private'
chapter('relay','Make the handoff','relay','2-3',[
 say("Each send carries the entire internal map to one reachable recipient, selected before incoming messages arrive. Messages arrive reliably at the end of the step."),
 quote('B','On the first step the explorer sends','to its teammate'),quote('B','Notice that the landers map hasnt changed yet','the information hasnt reached it'),quote('B','On the next step the teammate can send','the landers map updates'),take('B',1063.48,1070.34)])
chapters[-1]['memoryLayout']='relay'
chapter('learning','How we plan to teach the team','relay','3-4',[
 take('B',1425.46,1439.86),
 say("We train with MAPPO and a critic used only during training. The baseline uses the same network and observations, with peer sends enabled, but gives everyone one point per new lander cell. Our method adds a small early bonus, five extra points per POI and five hundred for completion. Difference rewards credit contributors; potential shaping gives uniquely known discoveries earlier feedback. We test each term separately. Duplicates earn nothing; sending costs only its action.")])
chapters[-1]['visualMode']='learning'
chapter('evaluation','What would convince us?','relay','5-6',[
 take('A',596.43,611.47),
 say("With equal budgets and at least five seeds, we compare completion time on a hundred common unseen maps, with ninety-five percent bootstrap intervals over seeds. We compare lander-only and handwritten relay strategies, blank messages to test listening, and vary map and team sizes. If learning stalls, we simplify the world, automate sends, or use a path planner, guided by exploration and delivery logs.")])
chapters[-1].update(visualMode='evaluation',memoryLayout='relay')
chapter('conclusion','One usable map, sooner','relay','1, 5',[
 take('A',163.37,180.63),
 say("Success means one usable map at the lander, sooner: a team that learns when to keep exploring and when to help bring its discoveries home.")])
chapters[-1].update(visualMode='conclusion',memoryLayout='relay')
