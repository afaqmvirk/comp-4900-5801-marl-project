import edit from './proposal-edit.json' with { type: 'json' };
export const {chapters,pieces,totalDuration,proposalCommit,proposalSHA256}=edit;
export const chapterStart=i=>chapters[i].start;
export const formatTime=t=>`${Math.floor(t/60)}:${String(Math.floor(t%60)).padStart(2,'0')}`;
export default edit;
