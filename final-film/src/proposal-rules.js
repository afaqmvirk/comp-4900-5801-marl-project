// Current proposal, a79cc4f. No distance limit; a touched hazard blocks the line.
export {touchesCell,clearLine,visibleCells,directions,key} from './rules.js';
import {clearLine} from './rules.js';
export const canContact=(a,b,hazards=[])=>clearLine(a,b,hazards,true);
export const allowedActions=(i,rovers,lander,hazards)=>['left','right','forward',...rovers.map((r,j)=>j!==i&&canContact([rovers[i].x,rovers[i].y],[r.x,r.y],hazards)?`send:${j}`:null),canContact([rovers[i].x,rovers[i].y],lander,hazards)?'send:L':null].filter(Boolean);
